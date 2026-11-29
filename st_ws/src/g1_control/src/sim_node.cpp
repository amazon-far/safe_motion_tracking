#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <iostream>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "geometry_msgs/msg/pose_stamped.hpp"
#include "rclcpp/rclcpp.hpp"
#include "unitree_hg/msg/low_cmd.hpp"
#include "unitree_hg/msg/low_state.hpp"
#include "unitree_hg/msg/motor_cmd.hpp"
#include "unitree_hg/msg/motor_state.hpp"
#include "unitree_hg/msg/imu_state.hpp"
#include "std_msgs/msg/empty.hpp"
#include "std_msgs/msg/bool.hpp"

#include <mujoco/mujoco.h>
#include <GLFW/glfw3.h>

using namespace std::chrono_literals;

class G1SimNode : public rclcpp::Node
{
public:
    G1SimNode() : Node("sim_node")
    {
        std::string default_model_path = DEFAULT_MODEL_PATH;
        this->declare_parameter("model_path", default_model_path);
        std::string model_path = this->get_parameter("model_path").as_string();
        this->declare_parameter("sim_freq_hz", 1000);
        this->declare_parameter("pub_freq_hz", 500);
        this->declare_parameter("viz_freq_hz", 50);
        const auto pelvis_topic = this->declare_parameter<std::string>(
            "pelvis_topic", "/vrpn_mocap/pelvis/pose");
        const auto cylinder_topic = this->declare_parameter<std::string>(
            "cylinder_topic", "/vrpn_mocap/cylinder/pose");
        cylinder_position_ = {
            this->declare_parameter("cylinder_x", 0.75),
            this->declare_parameter("cylinder_y", 0.0),
            this->declare_parameter("cylinder_z", 0.0),
        };
        cylinder_radius_ = this->declare_parameter("cylinder_radius", 0.25);
        workspace_bounds_ = {
            this->declare_parameter("workspace_xmin", -1.5),
            this->declare_parameter("workspace_xmax", 1.5),
            this->declare_parameter("workspace_ymin", -2.5),
            this->declare_parameter("workspace_ymax", 1.5),
        };
        if (cylinder_radius_ <= 0.0)
        {
            throw std::runtime_error("cylinder_radius must be positive");
        }
        if (workspace_bounds_[0] >= workspace_bounds_[1] ||
            workspace_bounds_[2] >= workspace_bounds_[3])
        {
            throw std::runtime_error(
                "workspace bounds must satisfy xmin < xmax and ymin < ymax");
        }
        // Virtual gantry parameters
        this->declare_parameter("gantry_kp_pos", 2000.0);
        this->declare_parameter("gantry_kd_pos", 200.0);
        this->declare_parameter("gantry_kp_rot", 200.0);
        this->declare_parameter("gantry_kd_rot", 20.0);
        this->declare_parameter("gantry_height_offset", 0.0);
        gantry_kp_pos_ = this->get_parameter("gantry_kp_pos").as_double();
        gantry_kd_pos_ = this->get_parameter("gantry_kd_pos").as_double();
        gantry_kp_rot_ = this->get_parameter("gantry_kp_rot").as_double();
        gantry_kd_rot_ = this->get_parameter("gantry_kd_rot").as_double();
        gantry_height_offset_ = this->get_parameter("gantry_height_offset").as_double();
        int sim_freq = this->get_parameter("sim_freq_hz").as_int();
        int pub_freq = this->get_parameter("pub_freq_hz").as_int();
        int viz_freq = this->get_parameter("viz_freq_hz").as_int();

        if (sim_freq % pub_freq != 0)
        {
            RCLCPP_WARN(this->get_logger(),
                        "Simulation frequency (%d Hz) should be a multiple of publish frequency (%d Hz)",
                        sim_freq, pub_freq);
        }
        sim_dt_ = std::chrono::nanoseconds(static_cast<int64_t>(1e9 / sim_freq));
        vis_dt_ = std::chrono::nanoseconds(static_cast<int64_t>(1e9 / viz_freq));
        publish_divisor_ = sim_freq / pub_freq;

        char error[1000];
        m_ = mj_loadXML(model_path.c_str(), nullptr, error, 1000);
        if (!m_)
        {
            RCLCPP_ERROR(this->get_logger(), "Could not load MuJoCo model: %s", error);
            exit(1);
        }
        if (m_->nu != NUM_JOINTS)
        {
            throw std::runtime_error("MuJoCo model must have 29 actuators");
        }
        m_->opt.timestep = 1.0 / sim_freq;
        for (int i = 0; i < NUM_JOINTS; ++i)
        {
            m_->actuator_gaintype[i] = mjGAIN_FIXED;
            m_->actuator_biastype[i] = mjBIAS_NONE;
            mju_zero(m_->actuator_gainprm + i * mjNGAIN, mjNGAIN);
            mju_zero(m_->actuator_biasprm + i * mjNBIAS, mjNBIAS);
            m_->actuator_gainprm[i * mjNGAIN] = 1.0;
            m_->actuator_ctrllimited[i] = 0;
        }
        d_ = mj_makeData(m_);
        total_mass_ = mj_getTotalmass(m_);

        // Initialize targets
        pd_target_q_.assign(NUM_JOINTS, 0.0);
        pd_target_dq_.assign(NUM_JOINTS, 0.0);
        pd_target_kp_.assign(NUM_JOINTS, 0.0);
        pd_target_kd_.assign(NUM_JOINTS, 0.0);
        pd_target_tau_.assign(NUM_JOINTS, 0.0);

        // QoS
        auto qos_best_effort_keep_last_volatile_depth_1 = rclcpp::QoS(rclcpp::KeepLast(1)).best_effort().durability_volatile();
        auto qos_reliable_keep_last_volatile_depth_1 = rclcpp::QoS(rclcpp::KeepLast(1)).reliable().durability_volatile();
        // Subscribers
        low_cmd_sub_ = this->create_subscription<unitree_hg::msg::LowCmd>(
            "/lowcmd", qos_best_effort_keep_last_volatile_depth_1, std::bind(&G1SimNode::low_cmd_callback, this, std::placeholders::_1));
        reset_sub_ = this->create_subscription<std_msgs::msg::Empty>(
            "/g1_control/reset", qos_reliable_keep_last_volatile_depth_1, std::bind(&G1SimNode::reset_callback, this, std::placeholders::_1));
        auto qos_reliable_keep_last_transient_depth_1 = rclcpp::QoS(rclcpp::KeepLast(1)).reliable().transient_local();
        gantry_sub_ = this->create_subscription<std_msgs::msg::Bool>(
            "/g1_control/sim_gantry", qos_reliable_keep_last_transient_depth_1, std::bind(&G1SimNode::gantry_callback, this, std::placeholders::_1));
        // Publishers
        low_state_pub_ = this->create_publisher<unitree_hg::msg::LowState>("/lowstate", qos_best_effort_keep_last_volatile_depth_1);
        pelvis_pose_pub_ = this->create_publisher<geometry_msgs::msg::PoseStamped>(
            pelvis_topic, qos_best_effort_keep_last_volatile_depth_1);
        cylinder_pose_pub_ = this->create_publisher<geometry_msgs::msg::PoseStamped>(
            cylinder_topic, qos_best_effort_keep_last_volatile_depth_1);

        torso_id_ = mj_name2id(m_, mjOBJ_BODY, "torso_link");
        if (torso_id_ == -1)
        {
            RCLCPP_ERROR(this->get_logger(), "Could not find body 'torso_link'");
            exit(1);
        }
        gyro_id_ = mj_name2id(m_, mjOBJ_SENSOR, "imu_ang_vel");
        accelerometer_id_ = mj_name2id(m_, mjOBJ_SENSOR, "imu_lin_acc");
        keyframe_id_ = mj_name2id(m_, mjOBJ_KEY, "home");
        if (gyro_id_ == -1)
        {
            RCLCPP_ERROR(this->get_logger(), "Could not find sensor 'imu_ang_vel'");
            exit(1);
        }
        if (accelerometer_id_ == -1)
        {
            RCLCPP_ERROR(this->get_logger(), "Could not find sensor 'imu_lin_acc'");
            exit(1);
        }
        if (keyframe_id_ == -1)
        {
            RCLCPP_ERROR(this->get_logger(), "Could not find keyframe 'home'");
            exit(1);
        }
        gyro_adr_ = m_->sensor_adr[gyro_id_];
        accelerometer_adr_ = m_->sensor_adr[accelerometer_id_];

        // Pre-allocate messages
        ls_msg_ = unitree_hg::msg::LowState();
        pelvis_pose_msg_.header.frame_id = "world";
        cylinder_pose_msg_.header.frame_id = "world";
        cylinder_pose_msg_.pose.position.x = cylinder_position_[0];
        cylinder_pose_msg_.pose.position.y = cylinder_position_[1];
        cylinder_pose_msg_.pose.position.z = cylinder_position_[2];
        cylinder_pose_msg_.pose.orientation.w = 1.0;

        // Perform an initial reset to the default standing position
        reset_callback(std::make_shared<std_msgs::msg::Empty>());

        running_ = true;
        physics_thread_ = std::thread(&G1SimNode::physics_loop, this);

        RCLCPP_INFO(this->get_logger(), "Simulation Node Started (sim: %d Hz, pub: %d Hz, viz: %d Hz)", sim_freq, pub_freq, viz_freq);
    }

    ~G1SimNode()
    {
        running_ = false;
        if (physics_thread_.joinable())
            physics_thread_.join();
        if (d_)
            mj_deleteData(d_);
        if (m_)
            mj_deleteModel(m_);
    }

    std::mutex &mutex() { return mtx_; }
    mjModel *m() { return m_; }
    mjData *d() { return d_; }
    std::chrono::nanoseconds vis_dt() const { return vis_dt_; }

    void add_safety_scene_to_viewer(mjvScene *scene) const
    {
        const mjtNum identity[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
        const float obstacle_color[4] = {0.9F, 0.15F, 0.1F, 0.72F};
        const float boundary_color[4] = {0.9F, 0.15F, 0.1F, 0.28F};
        constexpr mjtNum half_height = 1.5;
        constexpr mjtNum thickness = 0.015;

        if (scene->ngeom < scene->maxgeom)
        {
            const mjtNum size[3] = {cylinder_radius_, half_height, 0.0};
            const mjtNum position[3] = {
                cylinder_position_[0], cylinder_position_[1], half_height};
            mjv_initGeom(
                &scene->geoms[scene->ngeom++], mjGEOM_CYLINDER,
                size, position, identity, obstacle_color);
        }

        const mjtNum xmin = workspace_bounds_[0];
        const mjtNum xmax = workspace_bounds_[1];
        const mjtNum ymin = workspace_bounds_[2];
        const mjtNum ymax = workspace_bounds_[3];
        const mjtNum center_x = 0.5 * (xmin + xmax);
        const mjtNum center_y = 0.5 * (ymin + ymax);
        const mjtNum half_x = 0.5 * (xmax - xmin);
        const mjtNum half_y = 0.5 * (ymax - ymin);

        for (const mjtNum x : {xmin, xmax})
        {
            if (scene->ngeom >= scene->maxgeom)
                return;
            const mjtNum size[3] = {thickness, half_y + thickness, half_height};
            const mjtNum position[3] = {x, center_y, half_height};
            mjv_initGeom(
                &scene->geoms[scene->ngeom++], mjGEOM_BOX,
                size, position, identity, boundary_color);
        }
        for (const mjtNum y : {ymin, ymax})
        {
            if (scene->ngeom >= scene->maxgeom)
                return;
            const mjtNum size[3] = {half_x + thickness, thickness, half_height};
            const mjtNum position[3] = {center_x, y, half_height};
            mjv_initGeom(
                &scene->geoms[scene->ngeom++], mjGEOM_BOX,
                size, position, identity, boundary_color);
        }
    }

private:
    void low_cmd_callback(const unitree_hg::msg::LowCmd::SharedPtr msg)
    {
        std::lock_guard<std::mutex> lock(mtx_);
        for (int i = 0; i < NUM_JOINTS; ++i)
        {
            pd_target_q_[i] = msg->motor_cmd[i].q;
            pd_target_dq_[i] = msg->motor_cmd[i].dq;
            pd_target_kp_[i] = msg->motor_cmd[i].kp;
            pd_target_kd_[i] = msg->motor_cmd[i].kd;
            pd_target_tau_[i] = msg->motor_cmd[i].tau;
        }
        if (!cmd_received_)
        {
            cmd_received_ = true;
            RCLCPP_INFO(this->get_logger(), "First control command received, unpausing physics.");
        }
    }

    void gantry_callback(const std_msgs::msg::Bool::SharedPtr msg)
    {
        std::lock_guard<std::mutex> lock(mtx_);
        if (msg->data && !gantry_enabled_)
        {
            if (!cmd_received_)
            {
                d_->qpos[2] += gantry_height_offset_;
                mj_forward(m_, d_);
                set_gantry_anchor();
            }
            else
            {
                set_gantry_anchor();
                gantry_anchor_pos_[2] += gantry_height_offset_;
            }
            RCLCPP_INFO(this->get_logger(), "Virtual gantry enabled");
        }
        else if (!msg->data && gantry_enabled_)
        {
            mju_zero(d_->xfrc_applied + 6 * torso_id_, 6);
            RCLCPP_INFO(this->get_logger(), "Virtual gantry released");
        }
        gantry_enabled_ = msg->data;
    }

    // Anchor the virtual gantry at the current torso pose
    void set_gantry_anchor()
    {
        mju_copy3(gantry_anchor_pos_, d_->xpos + 3 * torso_id_);
        mju_copy4(gantry_anchor_quat_, d_->xquat + 4 * torso_id_);
    }

    void apply_gantry_wrench()
    {
        // Torso velocity: [angular; linear] in world frame
        mjtNum vel[6];
        mj_objectVelocity(m_, d_, mjOBJ_BODY, torso_id_, vel, 0);

        mjtNum *wrench = d_->xfrc_applied + 6 * torso_id_;
        // Position spring-damper, with gravity comp
        for (int i = 0; i < 3; ++i)
        {
            wrench[i] = gantry_kp_pos_ * (gantry_anchor_pos_[i] - d_->xpos[3 * torso_id_ + i]) - gantry_kd_pos_ * vel[3 + i];
        }
        wrench[2] -= total_mass_ * m_->opt.gravity[2];
        // Orientation spring-damper
        mjtNum quat[4] = {d_->xquat[4 * torso_id_], d_->xquat[4 * torso_id_ + 1],
                          d_->xquat[4 * torso_id_ + 2], d_->xquat[4 * torso_id_ + 3]};
        mjtNum err_body[3];
        mju_subQuat(err_body, gantry_anchor_quat_, quat);
        mjtNum err_world[3];
        mju_rotVecQuat(err_world, err_body, quat);
        for (int i = 0; i < 3; ++i)
        {
            wrench[3 + i] = gantry_kp_rot_ * err_world[i] - gantry_kd_rot_ * vel[i];
        }
    }

    void reset_callback(const std_msgs::msg::Empty::SharedPtr)
    {
        std::lock_guard<std::mutex> lock(mtx_);
        mj_resetDataKeyframe(m_, d_, keyframe_id_);
        if (gantry_enabled_)
        {
            d_->qpos[2] += gantry_height_offset_;
        }
        mj_forward(m_, d_);
        if (gantry_enabled_)
        {
            set_gantry_anchor();
        }
        // Reset control targets to the current state
        // Note that after the reset and mj_forward, qpos will match "home" keyframe
        for (int i = 0; i < NUM_JOINTS; ++i)
        {
            pd_target_q_[i] = d_->qpos[QPOS_MOTOR_OFFSET + i];
        }
        std::fill(pd_target_dq_.begin(), pd_target_dq_.end(), 0.0);
        std::fill(pd_target_kp_.begin(), pd_target_kp_.end(), 0.0);
        std::fill(pd_target_kd_.begin(), pd_target_kd_.end(), 0.0);
        std::fill(pd_target_tau_.begin(), pd_target_tau_.end(), 0.0);
        RCLCPP_INFO(this->get_logger(), "Resetting simulation");
    }

    void physics_loop()
    {
        auto next_time = std::chrono::steady_clock::now();
        int step_count = 0;

        while (running_ && rclcpp::ok())
        {
            // Default desired publishing rate: 500 Hz
            // Default sim stepping rate: 1000 Hz
            // Will publish if physics steps = multiple of 2
            bool should_publish = (step_count % publish_divisor_ == 0);

            { // Begin lock
                std::lock_guard<std::mutex> lock(mtx_);

                if (cmd_received_)
                {
                    // Step physics once initialized (keep paused until first command)
                    if (gantry_enabled_)
                    {
                        apply_gantry_wrench();
                    }
                    mj_step1(m_, d_);
                    apply_pd_control();
                    mj_step2(m_, d_);
                }

                if (should_publish)
                {
                    capture_state();
                }
            } // Release lock

            if (should_publish)
            {
                broadcast_state();
            }

            step_count++;
            next_time += sim_dt_;
            std::this_thread::sleep_until(next_time);
        }
    }

    void apply_pd_control()
    {
        for (int i = 0; i < NUM_JOINTS; ++i)
        {
            double q = d_->qpos[QPOS_MOTOR_OFFSET + i];
            double dq = d_->qvel[QVEL_MOTOR_OFFSET + i];
            double torque = pd_target_kp_[i] * (pd_target_q_[i] - q) +
                            pd_target_kd_[i] * (pd_target_dq_[i] - dq) +
                            pd_target_tau_[i];
            const double limit = std::max(
                std::abs(m_->actuator_forcerange[2 * i]),
                std::abs(m_->actuator_forcerange[2 * i + 1]));
            d_->ctrl[i] = std::clamp(torque, -limit, limit);
        }
    }

    // Copies data from MuJoCo to ROS messages
    void capture_state()
    {
        // IMU
        ls_msg_.imu_state.quaternion[0] = (float)d_->qpos[3];
        ls_msg_.imu_state.quaternion[1] = (float)d_->qpos[4];
        ls_msg_.imu_state.quaternion[2] = (float)d_->qpos[5];
        ls_msg_.imu_state.quaternion[3] = (float)d_->qpos[6];

        ls_msg_.imu_state.gyroscope[0] = (float)d_->sensordata[gyro_adr_];
        ls_msg_.imu_state.gyroscope[1] = (float)d_->sensordata[gyro_adr_ + 1];
        ls_msg_.imu_state.gyroscope[2] = (float)d_->sensordata[gyro_adr_ + 2];

        ls_msg_.imu_state.accelerometer[0] = (float)d_->sensordata[accelerometer_adr_];
        ls_msg_.imu_state.accelerometer[1] = (float)d_->sensordata[accelerometer_adr_ + 1];
        ls_msg_.imu_state.accelerometer[2] = (float)d_->sensordata[accelerometer_adr_ + 2];

        // Joint States
        for (int i = 0; i < NUM_JOINTS; ++i)
        {
            ls_msg_.motor_state[i].q = (float)d_->qpos[QPOS_MOTOR_OFFSET + i];
            ls_msg_.motor_state[i].dq = (float)d_->qvel[QVEL_MOTOR_OFFSET + i];
            ls_msg_.motor_state[i].tau_est = (float)d_->actuator_force[i];
        }

        pelvis_pose_msg_.pose.position.x = d_->qpos[0];
        pelvis_pose_msg_.pose.position.y = d_->qpos[1];
        pelvis_pose_msg_.pose.position.z = d_->qpos[2];
        pelvis_pose_msg_.pose.orientation.w = d_->qpos[3];
        pelvis_pose_msg_.pose.orientation.x = d_->qpos[4];
        pelvis_pose_msg_.pose.orientation.y = d_->qpos[5];
        pelvis_pose_msg_.pose.orientation.z = d_->qpos[6];
    }

    // Publishes to ROS 2
    void broadcast_state()
    {
        const auto stamp = this->now();
        pelvis_pose_msg_.header.stamp = stamp;
        cylinder_pose_msg_.header.stamp = stamp;
        low_state_pub_->publish(ls_msg_);
        pelvis_pose_pub_->publish(pelvis_pose_msg_);
        cylinder_pose_pub_->publish(cylinder_pose_msg_);
    }

    // Pre-allocated Message Members
    unitree_hg::msg::LowState ls_msg_;
    geometry_msgs::msg::PoseStamped pelvis_pose_msg_;
    geometry_msgs::msg::PoseStamped cylinder_pose_msg_;

    static constexpr int NUM_JOINTS = 29;
    static constexpr int QPOS_MOTOR_OFFSET = 7;
    static constexpr int QVEL_MOTOR_OFFSET = 6;

    std::chrono::nanoseconds sim_dt_;
    int publish_divisor_;
    std::chrono::nanoseconds vis_dt_;

    mjModel *m_ = nullptr;
    mjData *d_ = nullptr;
    std::mutex mtx_;
    std::atomic<bool> running_;
    std::atomic<bool> cmd_received_{false};
    std::thread physics_thread_;

    std::vector<double> pd_target_q_, pd_target_dq_, pd_target_kp_, pd_target_kd_, pd_target_tau_;
    rclcpp::Subscription<unitree_hg::msg::LowCmd>::SharedPtr low_cmd_sub_;
    rclcpp::Subscription<std_msgs::msg::Empty>::SharedPtr reset_sub_;
    rclcpp::Subscription<std_msgs::msg::Bool>::SharedPtr gantry_sub_;
    rclcpp::Publisher<unitree_hg::msg::LowState>::SharedPtr low_state_pub_;
    rclcpp::Publisher<geometry_msgs::msg::PoseStamped>::SharedPtr pelvis_pose_pub_;
    rclcpp::Publisher<geometry_msgs::msg::PoseStamped>::SharedPtr cylinder_pose_pub_;

    std::array<double, 3> cylinder_position_{};
    std::array<double, 4> workspace_bounds_{};
    double cylinder_radius_ = 0.2;

    // Virtual gantry parameters
    std::atomic<bool> gantry_enabled_{false};
    mjtNum gantry_anchor_pos_[3];
    mjtNum gantry_anchor_quat_[4];
    double gantry_kp_pos_, gantry_kd_pos_, gantry_kp_rot_, gantry_kd_rot_;
    double gantry_height_offset_;
    double total_mass_;

    int torso_id_ = -1;
    int gyro_id_ = -1;
    int accelerometer_id_ = -1;
    int gyro_adr_ = -1;
    int accelerometer_adr_ = -1;
    int keyframe_id_ = -1;
};

// Global MuJoCo objects for GLFW callbacks
mjModel *m = nullptr;
mjData *d = nullptr;
mjvScene scn;
mjvCamera cam;
mjvOption opt;
mjrContext con;

// mouse state
bool button_left = false;
bool button_middle = false;
bool button_right = false;
double lastx = 0;
double lasty = 0;

void mouse_button(GLFWwindow *window, int, int, int)
{
    // update button state
    button_left = (glfwGetMouseButton(window, GLFW_MOUSE_BUTTON_LEFT) == GLFW_PRESS);
    button_middle = (glfwGetMouseButton(window, GLFW_MOUSE_BUTTON_MIDDLE) == GLFW_PRESS);
    button_right = (glfwGetMouseButton(window, GLFW_MOUSE_BUTTON_RIGHT) == GLFW_PRESS);

    // update previous mouse position
    glfwGetCursorPos(window, &lastx, &lasty);
}

void mouse_move(GLFWwindow *window, double xpos, double ypos)
{
    // no buttons pressed: nothing to do
    if (!button_left && !button_middle && !button_right)
    {
        return;
    }

    // compute mouse displacement, save
    double dx = xpos - lastx;
    double dy = ypos - lasty;
    lastx = xpos;
    lasty = ypos;

    // get current window size
    int width, height;
    glfwGetWindowSize(window, &width, &height);

    // get shift key state
    bool mod_shift = (glfwGetKey(window, GLFW_KEY_LEFT_SHIFT) == GLFW_PRESS ||
                      glfwGetKey(window, GLFW_KEY_RIGHT_SHIFT) == GLFW_PRESS);

    // determine action based on mouse button
    mjtMouse action;
    if (button_right)
    {
        action = mod_shift ? mjMOUSE_MOVE_H : mjMOUSE_MOVE_V;
    }
    else if (button_left)
    {
        action = mod_shift ? mjMOUSE_ROTATE_H : mjMOUSE_ROTATE_V;
    }
    else
    {
        action = mjMOUSE_ZOOM;
    }

    // move camera
    mjv_moveCamera(m, action, dx / height, dy / height, &scn, &cam);
}

void scroll(GLFWwindow *, double, double yoffset)
{
    // emulate zoom with scroll wheel
    mjv_moveCamera(m, mjMOUSE_ZOOM, 0, -0.05 * yoffset, &scn, &cam);
}

int main(int argc, char **argv)
{
    rclcpp::init(argc, argv);
    auto node = std::make_shared<G1SimNode>();
    m = node->m();
    d = node->d();

    if (!glfwInit())
        return 1;
    GLFWwindow *window = glfwCreateWindow(1200, 900, "G1 Simulation", NULL, NULL);
    glfwMakeContextCurrent(window);
    glfwSwapInterval(1);

    mjv_defaultCamera(&cam);
    mjv_defaultOption(&opt);
    mjv_defaultScene(&scn);
    mjr_defaultContext(&con);
    mjv_makeScene(m, &scn, 2000);
    mjr_makeContext(m, &con, mjFONTSCALE_150);

    // Track pelvis
    int pelvis_id = mj_name2id(m, mjOBJ_BODY, "pelvis");
    if (pelvis_id != -1)
    {
        cam.type = mjCAMERA_TRACKING;
        cam.trackbodyid = pelvis_id;
        cam.distance = 2.0;
        cam.lookat[0] = 0;
        cam.lookat[1] = 0;
        cam.lookat[2] = 0.8; // Approx pelvis height
    }

    glfwSetCursorPosCallback(window, mouse_move);
    glfwSetMouseButtonCallback(window, mouse_button);
    glfwSetScrollCallback(window, scroll);

    // Simple thread for ROS2 spinner
    std::thread spin_thread([&]()
                            { rclcpp::spin(node); });

    while (!glfwWindowShouldClose(window) && rclcpp::ok())
    {
        {
            std::lock_guard<std::mutex> lock(node->mutex());
            mjv_updateScene(m, d, &opt, NULL, &cam, mjCAT_ALL, &scn);
            node->add_safety_scene_to_viewer(&scn);
        }

        mjrRect viewport = {0, 0, 0, 0};
        glfwGetFramebufferSize(window, &viewport.width, &viewport.height);
        mjr_render(viewport, &scn, &con);
        glfwSwapBuffers(window);
        glfwPollEvents();
        std::this_thread::sleep_for(node->vis_dt());
    }

    rclcpp::shutdown();
    if (spin_thread.joinable())
        spin_thread.join();
    glfwTerminate();

    return 0;
}
