#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <functional>
#include <initializer_list>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include <Eigen/Geometry>
#include <mujoco/mujoco.h>
#include <onnxruntime_cxx_api.h>
#include <rclcpp/rclcpp.hpp>
#include <std_msgs/msg/bool.hpp>
#include <std_msgs/msg/empty.hpp>

#include <g1_control_msgs/msg/robot_command.hpp>
#include <g1_control_msgs/msg/robot_state.hpp>
#include <g1_control_msgs/msg/frame_state.hpp>
#include <g1_control_msgs/msg/safety_scene.hpp>

namespace
{
constexpr size_t kNumJoints = 29;
constexpr size_t kNumSpheres = 10;
constexpr size_t kNumScenePrimitives = 5;
constexpr size_t kNominalTrackingObservationSize = 154;
constexpr size_t kSafeTrackingObservationSize = 224;
constexpr size_t kRecoveryObservationSize = 154;
constexpr size_t kSafetyOffset = kNominalTrackingObservationSize;
constexpr double kVelocityEma = 0.5;
constexpr double kProximityAlpha = 2.0;
constexpr double kSoftminK = 10.0;

const std::array<const char *, kNumSpheres> kSphereBodies = {
    "pelvis",
    "torso_link",
    "right_ankle_roll_link",
    "left_ankle_roll_link",
    "right_wrist_yaw_link",
    "left_wrist_yaw_link",
    "left_elbow_link",
    "right_elbow_link",
    "right_knee_link",
    "left_knee_link",
};
const std::array<std::array<double, 3>, kNumSpheres> kSphereCenters = {{
    {0.0, 0.0, 0.0},
    {0.0, 0.0, 0.35},
    {0.035, 0.0, 0.0},
    {0.035, 0.0, 0.0},
    {0.1, 0.0, 0.0},
    {0.1, 0.0, 0.0},
    {0.0, 0.0, 0.0},
    {0.0, 0.0, 0.0},
    {0.0, 0.0, 0.0},
    {0.0, 0.0, 0.0},
}};
const std::array<double, kNumSpheres> kSphereRadii = {
    0.175, 0.175, 0.15, 0.15, 0.1,
    0.1, 0.075, 0.075, 0.1, 0.1,
};

struct MotionHeader
{
  char magic[8];
  uint32_t version;
  uint32_t frames;
  uint32_t joints;
  uint32_t spheres;
  float fps;
};
static_assert(sizeof(MotionHeader) == 28);

struct Motion
{
  uint32_t frames;
  float fps;
  std::vector<float> joint_position;
  std::vector<float> joint_velocity;
  std::vector<float> anchor_position;
  std::vector<float> anchor_quaternion;
  std::vector<float> sphere_position;
};

struct PolicySession
{
  std::unique_ptr<Ort::Session> session;
  std::string input_name;
  std::string output_name;
  size_t observation_size = 0;
};

struct RobotKinematics
{
  Eigen::Vector3d relative_anchor_position;
  Eigen::Quaterniond relative_anchor_quaternion;
  Eigen::Quaterniond current_anchor_quaternion;
};

std::string shape_string(const std::vector<int64_t> &shape)
{
  std::string value = "[";
  for (size_t i = 0; i < shape.size(); ++i)
  {
    if (i > 0)
    {
      value += ", ";
    }
    value += std::to_string(shape[i]);
  }
  return value + "]";
}

void read_floats(std::ifstream &stream, std::vector<float> &values, size_t count)
{
  values.resize(count);
  stream.read(reinterpret_cast<char *>(values.data()), count * sizeof(float));
  if (!stream)
  {
    throw std::runtime_error("Unexpected end of motion file");
  }
}

Motion load_motion(const std::string &path)
{
  std::ifstream stream(path, std::ios::binary);
  if (!stream)
  {
    throw std::runtime_error("Could not open motion file: " + path);
  }

  MotionHeader header{};
  stream.read(reinterpret_cast<char *>(&header), sizeof(header));
  if (std::memcmp(header.magic, "STMOTION", 8) != 0 ||
      header.version != 1 || header.frames == 0 || header.fps <= 0.0F ||
      header.joints != kNumJoints || header.spheres != kNumSpheres)
  {
    throw std::runtime_error("Unsupported motion file");
  }

  Motion motion{header.frames, header.fps, {}, {}, {}, {}, {}};
  read_floats(stream, motion.joint_position, header.frames * header.joints);
  read_floats(stream, motion.joint_velocity, header.frames * header.joints);
  read_floats(stream, motion.anchor_position, header.frames * 3);
  read_floats(stream, motion.anchor_quaternion, header.frames * 4);
  read_floats(
      stream, motion.sphere_position,
      header.frames * header.spheres * 3);
  return motion;
}

struct ProximityMetrics
{
  double value;
  double rate;
  Eigen::Vector3d gradient;
};

ProximityMetrics proximity_metrics(
    const Eigen::Vector3d &sphere_position_w,
    const Eigen::Vector3d &sphere_velocity_w,
    double sphere_radius,
    const Eigen::Vector2d &cylinder_position_w,
    const Eigen::Vector2d &cylinder_velocity_w,
    double cylinder_radius,
    bool cylinder_active,
    const std::array<double, 4> &box,
    bool box_active)
{
  std::array<double, kNumScenePrimitives> clearance{};
  std::array<double, kNumScenePrimitives> clearance_rate{};
  std::array<Eigen::Vector3d, kNumScenePrimitives> direction{};
  std::array<bool, kNumScenePrimitives> active{};

  if (cylinder_active)
  {
    const Eigen::Vector2d delta =
        sphere_position_w.head<2>() - cylinder_position_w;
    const double distance = std::sqrt(delta.squaredNorm() + 1.0e-12);
    direction[0] = Eigen::Vector3d(delta.x() / distance, delta.y() / distance, 0.0);
    clearance[0] = distance - sphere_radius - cylinder_radius;
    clearance_rate[0] = direction[0].head<2>().dot(
        sphere_velocity_w.head<2>() - cylinder_velocity_w);
    active[0] = true;
  }
  if (box_active)
  {
    clearance[1] = sphere_position_w.x() - box[0] - sphere_radius;
    clearance[2] = box[1] - sphere_position_w.x() - sphere_radius;
    clearance[3] = sphere_position_w.y() - box[2] - sphere_radius;
    clearance[4] = box[3] - sphere_position_w.y() - sphere_radius;
    direction[1] = Eigen::Vector3d::UnitX();
    direction[2] = -Eigen::Vector3d::UnitX();
    direction[3] = Eigen::Vector3d::UnitY();
    direction[4] = -Eigen::Vector3d::UnitY();
    for (size_t i = 1; i < kNumScenePrimitives; ++i)
    {
      clearance_rate[i] = direction[i].dot(sphere_velocity_w);
      active[i] = true;
    }
  }

  double minimum = 1.0e3;
  bool any_active = false;
  for (size_t i = 0; i < kNumScenePrimitives; ++i)
  {
    if (!active[i])
    {
      continue;
    }
    any_active = true;
    minimum = std::min(minimum, clearance[i]);
  }
  if (!any_active)
  {
    return {0.0, 0.0, Eigen::Vector3d::Zero()};
  }

  std::array<double, kNumScenePrimitives> weight{};
  double weight_sum = 0.0;
  for (size_t i = 0; i < kNumScenePrimitives; ++i)
  {
    if (active[i])
    {
      weight[i] = std::exp(-kSoftminK * (clearance[i] - minimum));
      weight_sum += weight[i];
    }
  }

  Eigen::Vector3d clearance_gradient = Eigen::Vector3d::Zero();
  double smooth_clearance_rate = 0.0;
  for (size_t i = 0; i < kNumScenePrimitives; ++i)
  {
    if (!active[i])
    {
      continue;
    }
    weight[i] /= weight_sum;
    clearance_gradient += weight[i] * direction[i];
    smooth_clearance_rate += weight[i] * clearance_rate[i];
  }

  const double smooth_clearance =
      minimum - std::log(weight_sum) / kSoftminK;
  const double value = smooth_clearance >= 0.0
                           ? std::exp(-kProximityAlpha * smooth_clearance)
                           : 1.0 - kProximityAlpha * smooth_clearance;
  const double derivative =
      smooth_clearance >= 0.0 ? -kProximityAlpha * value : -kProximityAlpha;
  return {
      value,
      derivative * smooth_clearance_rate,
      derivative * clearance_gradient,
  };
}

Eigen::Quaterniond yaw_quaternion(const Eigen::Quaterniond &quaternion)
{
  const double yaw = std::atan2(
      2.0 * (quaternion.w() * quaternion.z() +
             quaternion.x() * quaternion.y()),
      1.0 - 2.0 * (
          quaternion.y() * quaternion.y() +
          quaternion.z() * quaternion.z()));
  return Eigen::Quaterniond(
      std::cos(0.5 * yaw), 0.0, 0.0, std::sin(0.5 * yaw));
}

Eigen::Quaterniond projected_yaw_quaternion(
    const Eigen::Quaterniond &quaternion)
{
  const Eigen::Vector3d x_axis = quaternion * Eigen::Vector3d::UnitX();
  const Eigen::Vector3d z_axis = quaternion * Eigen::Vector3d::UnitZ();
  Eigen::Vector2d heading = x_axis.head<2>();
  if (heading.norm() <= 0.1)
  {
    heading = z_axis.head<2>();
    if (x_axis.z() >= 0.0)
    {
      heading = -heading;
    }
  }
  const double yaw = std::atan2(heading.y(), heading.x());
  return Eigen::Quaterniond(
      std::cos(0.5 * yaw), 0.0, 0.0, std::sin(0.5 * yaw));
}
}  // namespace

class OnnxPolicyNode : public rclcpp::Node
{
public:
  OnnxPolicyNode()
  : Node("onnx_policy_node"),
    ort_env_(ORT_LOGGING_LEVEL_WARNING, "safe_tracking"),
    memory_info_(Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault))
  {
    const auto policy_path = declare_parameter<std::string>("policy_path", "");
    const auto recovery_policy_path =
        declare_parameter<std::string>("recovery_policy_path", "");
    const auto motion_path = declare_parameter<std::string>("motion_path", "");
    const auto model_path = declare_parameter<std::string>("model_path", "");
    const auto motion_start_frame =
        declare_parameter<int64_t>("motion_start_frame", 0);
    safety_enabled_ = declare_parameter<bool>("safety_enabled", true);
    enabled_ = declare_parameter<bool>("auto_start", false);
    if (policy_path.empty() || recovery_policy_path.empty() ||
        motion_path.empty() || model_path.empty())
    {
      throw std::runtime_error(
              "policy_path, recovery_policy_path, motion_path, and model_path "
              "are required");
    }

    load_model(model_path);
    motion_ = load_motion(motion_path);
    if (motion_start_frame < 0 ||
        static_cast<uint64_t>(motion_start_frame) >= motion_.frames)
    {
      throw std::runtime_error(
              "motion_start_frame must be between 0 and " +
              std::to_string(motion_.frames - 1));
    }
    motion_start_frame_ = static_cast<size_t>(motion_start_frame);
    frame_ = motion_start_frame_;
    ort_env_.DisableTelemetryEvents();
    session_options_.SetIntraOpNumThreads(1);
    session_options_.SetInterOpNumThreads(1);
    session_options_.SetGraphOptimizationLevel(
        GraphOptimizationLevel::ORT_ENABLE_ALL);
    load_policy(
        policy_path,
        {kNominalTrackingObservationSize, kSafeTrackingObservationSize},
        "tracking", tracking_policy_);
    load_policy(
        recovery_policy_path, {kRecoveryObservationSize}, "recovery",
        recovery_policy_);
    if (tracking_policy_.observation_size == kNominalTrackingObservationSize &&
        safety_enabled_)
    {
      RCLCPP_WARN(
          get_logger(),
          "Tracking policy has %zu inputs and does not consume safety "
          "observations; disabling safety observation computation",
          tracking_policy_.observation_size);
      safety_enabled_ = false;
    }

    auto qos = rclcpp::QoS(rclcpp::KeepLast(1)).best_effort().durability_volatile();
    auto enable_qos =
        rclcpp::QoS(rclcpp::KeepLast(1)).reliable().transient_local();
    auto heartbeat_qos =
        rclcpp::QoS(rclcpp::KeepLast(1)).reliable().durability_volatile();
    state_sub_ = create_subscription<g1_control_msgs::msg::RobotState>(
        "/g1_control/robot_state", qos,
        [this](g1_control_msgs::msg::RobotState::SharedPtr msg)
        {
          state_ = *msg;
          have_state_ = true;
        });
    root_state_sub_ = create_subscription<g1_control_msgs::msg::FrameState>(
        "/g1_control/root_state", qos,
        [this](g1_control_msgs::msg::FrameState::SharedPtr msg)
        {
          root_state_ = *msg;
          have_root_state_ = true;
        });
    scene_sub_ = create_subscription<g1_control_msgs::msg::SafetyScene>(
        "/g1_control/safety_scene", qos,
        [this](g1_control_msgs::msg::SafetyScene::SharedPtr msg)
        {
          scene_ = *msg;
          have_scene_ = true;
        });
    enable_sub_ = create_subscription<std_msgs::msg::Bool>(
        "/g1_control/policy_enabled", enable_qos,
        [this](std_msgs::msg::Bool::SharedPtr msg)
        {
          if (enabled_ == msg->data)
          {
            return;
          }
          enabled_ = msg->data;
          reset();
        });
    recovery_sub_ = create_subscription<std_msgs::msg::Bool>(
        "/g1_control/policy_stand", enable_qos,
        [this](std_msgs::msg::Bool::SharedPtr msg)
        {
          if (recovery_mode_ == msg->data)
          {
            return;
          }
          set_recovery_mode(msg->data);
        });
    reset_sub_ = create_subscription<std_msgs::msg::Empty>(
        "/g1_control/reset", qos,
        [this](std_msgs::msg::Empty::SharedPtr) { reset(); });
    command_pub_ = create_publisher<g1_control_msgs::msg::RobotCommand>(
        "/g1_control/robot_command", qos);
    policy_ready_pub_ = create_publisher<std_msgs::msg::Bool>(
        "/g1_control/policy_ready", heartbeat_qos);

    const auto period = std::chrono::duration<double>(1.0 / motion_.fps);
    timer_ = create_wall_timer(
        std::chrono::duration_cast<std::chrono::nanoseconds>(period),
        std::bind(&OnnxPolicyNode::step, this));
    ready_timer_ = create_wall_timer(
        std::chrono::milliseconds(100),
        std::bind(&OnnxPolicyNode::publish_ready, this));
    publish_ready();

    RCLCPP_INFO(
        get_logger(),
        "Loaded %zu-input tracking and %zu-input recovery policies with %u "
        "motion frames at %.1f Hz; tracking starts at frame %zu (%.2f s)",
        tracking_policy_.observation_size,
        recovery_policy_.observation_size,
        motion_.frames, motion_.fps, motion_start_frame_,
        motion_start_frame_ / motion_.fps);
  }

  ~OnnxPolicyNode() override
  {
    if (data_ != nullptr)
    {
      mj_deleteData(data_);
    }
    if (model_ != nullptr)
    {
      mj_deleteModel(model_);
    }
  }

private:
  void publish_ready()
  {
    std_msgs::msg::Bool message;
    message.data = true;
    policy_ready_pub_->publish(message);
  }

  void load_model(const std::string &path)
  {
    char error[1024] = {};
    model_ = mj_loadXML(path.c_str(), nullptr, error, sizeof(error));
    if (model_ == nullptr)
    {
      throw std::runtime_error(error);
    }
    if (model_->nu != static_cast<int>(kNumJoints))
    {
      throw std::runtime_error("Expected a 29-joint model");
    }

    data_ = mj_makeData(model_);
    anchor_body_id_ = mj_name2id(model_, mjOBJ_BODY, "torso_link");
    const int home_id = mj_name2id(model_, mjOBJ_KEY, "home");
    if (anchor_body_id_ < 0 || home_id < 0)
    {
      throw std::runtime_error("Model must contain torso_link and home keyframe");
    }

    for (size_t i = 0; i < kNumJoints; ++i)
    {
      home_[i] = model_->key_qpos[home_id * model_->nq + 7 + i];
      kp_[i] = model_->actuator_gainprm[i * mjNGAIN];
      kd_[i] = -model_->actuator_biasprm[i * mjNBIAS + 2];
      const double effort = std::max(
          std::abs(model_->actuator_forcerange[2 * i]),
          std::abs(model_->actuator_forcerange[2 * i + 1]));
      action_scale_[i] = 0.25 * effort / kp_[i];
    }
    for (size_t i = 0; i < kNumSpheres; ++i)
    {
      sphere_body_ids_[i] =
          mj_name2id(model_, mjOBJ_BODY, kSphereBodies[i]);
      if (sphere_body_ids_[i] < 0)
      {
        throw std::runtime_error(
                std::string("Missing sphere body: ") + kSphereBodies[i]);
      }
    }

    mju_copy(
        data_->qpos, model_->key_qpos + home_id * model_->nq, model_->nq);
    mj_forward(model_, data_);
    const double *anchor_quaternion = data_->xquat + 4 * anchor_body_id_;
    home_anchor_quaternion_ = Eigen::Quaterniond(
        anchor_quaternion[0], anchor_quaternion[1],
        anchor_quaternion[2], anchor_quaternion[3]);
    home_anchor_quaternion_.normalize();
  }

  void load_policy(
      const std::string &path,
      std::initializer_list<size_t> observation_sizes,
      const std::string &name,
      PolicySession &policy)
  {
    policy.session = std::make_unique<Ort::Session>(
        ort_env_, path.c_str(), session_options_);
    if (policy.session->GetInputCount() != 1 ||
        policy.session->GetOutputCount() != 1)
    {
      throw std::runtime_error(name + " policy must have one input and one output");
    }

    Ort::AllocatorWithDefaultOptions allocator;
    policy.input_name =
        policy.session->GetInputNameAllocated(0, allocator).get();
    policy.output_name =
        policy.session->GetOutputNameAllocated(0, allocator).get();

    const auto input_type_info = policy.session->GetInputTypeInfo(0);
    const auto input_info = input_type_info.GetTensorTypeAndShapeInfo();
    const auto input_shape = input_info.GetShape();
    const bool valid_observation_size =
        input_shape.size() == 2 && input_shape[1] > 0 &&
        std::find(
            observation_sizes.begin(), observation_sizes.end(),
            static_cast<size_t>(input_shape[1])) != observation_sizes.end();
    if (input_info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
        input_shape.size() != 2 ||
        (input_shape[0] > 0 && input_shape[0] != 1) ||
        !valid_observation_size)
    {
      std::string expected_sizes;
      for (const size_t observation_size : observation_sizes)
      {
        if (!expected_sizes.empty())
        {
          expected_sizes += " or ";
        }
        expected_sizes += std::to_string(observation_size);
      }
      throw std::runtime_error(
              name + " policy input must have shape [N, " + expected_sizes +
              "] and float elements; got " +
              shape_string(input_shape) + " with element type " +
              std::to_string(static_cast<int>(input_info.GetElementType())));
    }
    policy.observation_size = static_cast<size_t>(input_shape[1]);

    const auto output_type_info = policy.session->GetOutputTypeInfo(0);
    const auto output_info = output_type_info.GetTensorTypeAndShapeInfo();
    const auto output_shape = output_info.GetShape();
    if (output_info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
        output_shape.size() != 2 ||
        (output_shape[0] > 0 && output_shape[0] != 1) ||
        output_shape[1] != static_cast<int64_t>(kNumJoints))
    {
      throw std::runtime_error(
              name + " policy output must have shape [N, 29] and float "
              "elements; got " + shape_string(output_shape) +
              " with element type " +
              std::to_string(static_cast<int>(output_info.GetElementType())));
    }
  }

  void reset()
  {
    frame_ = motion_start_frame_;
    last_action_.fill(0.0F);
    tracking_yaw_initialized_ = false;
    reset_safety_state();
  }

  void reset_safety_state()
  {
    safety_initialized_ = false;
    previous_cylinder_active_ = false;
    for (size_t i = 0; i < kNumSpheres; ++i)
    {
      sphere_velocity_[i].setZero();
    }
    cylinder_velocity_.setZero();
  }

  void set_recovery_mode(bool enabled)
  {
    recovery_mode_ = enabled;
    frame_ = motion_start_frame_;
    tracking_yaw_initialized_ = false;
    reset_safety_state();
    // Recovery starts from the live tracking action; tracking restarts as a new episode.
    if (!recovery_mode_)
    {
      last_action_.fill(0.0F);
    }
  }

  std::array<float, kNumJoints> run_policy(
      PolicySession &policy, float *observation)
  {
    const std::array<int64_t, 2> input_shape{
        1, static_cast<int64_t>(policy.observation_size)};
    auto input = Ort::Value::CreateTensor<float>(
        memory_info_, observation, policy.observation_size,
        input_shape.data(), input_shape.size());
    const char *input_names[] = {policy.input_name.c_str()};
    const char *output_names[] = {policy.output_name.c_str()};
    auto outputs = policy.session->Run(
        Ort::RunOptions{nullptr}, input_names, &input, 1, output_names, 1);
    if (outputs[0].GetTensorTypeAndShapeInfo().GetElementCount() != kNumJoints)
    {
      throw std::runtime_error("Policy returned an unexpected action size");
    }

    std::array<float, kNumJoints> action{};
    const float *values = outputs[0].GetTensorData<float>();
    std::copy(values, values + kNumJoints, action.begin());
    return action;
  }

  void step()
  {
    if (!enabled_ || !have_state_)
    {
      return;
    }

    std::array<float, kNumJoints> action{};
    if (recovery_mode_)
    {
      auto observation = build_recovery_observation();
      action = run_policy(recovery_policy_, observation.data());
    }
    else
    {
      const size_t frame = std::min<size_t>(frame_, motion_.frames - 1);
      auto observation = build_tracking_observation(frame);
      action = run_policy(tracking_policy_, observation.data());
    }

    g1_control_msgs::msg::RobotCommand command;
    for (size_t i = 0; i < kNumJoints; ++i)
    {
      last_action_[i] = action[i];
      command.q[i] = home_[i] + action_scale_[i] * action[i];
      command.dq[i] = 0.0;
      command.tau[i] = 0.0;
      command.kp[i] = kp_[i];
      command.kd[i] = kd_[i];
    }
    command_pub_->publish(command);
    if (!recovery_mode_)
    {
      frame_ = std::min<size_t>(frame_ + 1, motion_.frames - 1);
    }
  }

  RobotKinematics update_robot_kinematics()
  {
    Eigen::Quaterniond imu_root_quaternion(
        state_.quaternion[0], state_.quaternion[1],
        state_.quaternion[2], state_.quaternion[3]);
    if (imu_root_quaternion.norm() < 1.0e-6)
    {
      imu_root_quaternion = Eigen::Quaterniond::Identity();
    }
    imu_root_quaternion.normalize();

    data_->qpos[0] = 0.0;
    data_->qpos[1] = 0.0;
    data_->qpos[2] = 0.0;
    data_->qpos[3] = 1.0;
    data_->qpos[4] = 0.0;
    data_->qpos[5] = 0.0;
    data_->qpos[6] = 0.0;
    for (size_t i = 0; i < kNumJoints; ++i)
    {
      data_->qpos[7 + i] = state_.q[i];
    }
    mj_forward(model_, data_);

    const double *anchor = data_->xquat + 4 * anchor_body_id_;
    const Eigen::Quaterniond relative_anchor(
        anchor[0], anchor[1], anchor[2], anchor[3]);
    Eigen::Quaterniond current_anchor = imu_root_quaternion * relative_anchor;
    current_anchor.normalize();
    const double *anchor_position = data_->xpos + 3 * anchor_body_id_;
    const Eigen::Vector3d relative_anchor_position(
        anchor_position[0], anchor_position[1], anchor_position[2]);
    return {
        relative_anchor_position,
        relative_anchor,
        current_anchor,
    };
  }

  std::array<float, kSafeTrackingObservationSize> build_tracking_observation(
      size_t frame)
  {
    const RobotKinematics kinematics = update_robot_kinematics();
    const size_t quat_offset = 4 * frame;
    const Eigen::Quaterniond reference_anchor =
        Eigen::Quaterniond(
            motion_.anchor_quaternion[quat_offset],
            motion_.anchor_quaternion[quat_offset + 1],
            motion_.anchor_quaternion[quat_offset + 2],
            motion_.anchor_quaternion[quat_offset + 3]);
    if (!tracking_yaw_initialized_)
    {
      tracking_yaw_offset_ = projected_yaw_quaternion(
          kinematics.current_anchor_quaternion *
          reference_anchor.conjugate());
      tracking_yaw_initialized_ = true;
    }
    const Eigen::Quaterniond target_anchor =
        tracking_yaw_offset_ * reference_anchor;
    const Eigen::Matrix3d orientation =
        (kinematics.current_anchor_quaternion.conjugate() * target_anchor)
            .normalized().toRotationMatrix();

    std::array<float, kSafeTrackingObservationSize> observation{};
    const size_t joint_offset = frame * kNumJoints;
    for (size_t i = 0; i < kNumJoints; ++i)
    {
      observation[i] = motion_.joint_position[joint_offset + i];
      observation[29 + i] =
          motion_.joint_velocity[joint_offset + i];
      observation[67 + i] = state_.q[i] - home_[i];
      observation[96 + i] = state_.dq[i];
      observation[125 + i] = last_action_[i];
    }
    observation[58] = orientation(0, 0);
    observation[59] = orientation(0, 1);
    observation[60] = orientation(1, 0);
    observation[61] = orientation(1, 1);
    observation[62] = orientation(2, 0);
    observation[63] = orientation(2, 1);
    for (size_t i = 0; i < 3; ++i)
    {
      observation[64 + i] = state_.gyroscope[i];
    }
    fill_safety_observation(
        observation, frame, kinematics.relative_anchor_position,
        kinematics.relative_anchor_quaternion);
    for (float &value : observation)
    {
      value = std::clamp(value, -100.0F, 100.0F);
    }
    return observation;
  }

  std::array<float, kRecoveryObservationSize> build_recovery_observation()
  {
    // Matches the RecoveryEnv actor observation.
    const RobotKinematics kinematics = update_robot_kinematics();
    const Eigen::Quaterniond yaw_delta = projected_yaw_quaternion(
        kinematics.current_anchor_quaternion *
        home_anchor_quaternion_.conjugate());
    const Eigen::Quaterniond target_anchor =
        yaw_delta * home_anchor_quaternion_;
    const Eigen::Matrix3d orientation =
        (kinematics.current_anchor_quaternion.conjugate() * target_anchor)
            .normalized().toRotationMatrix();

    std::array<float, kRecoveryObservationSize> observation{};
    for (size_t i = 0; i < kNumJoints; ++i)
    {
      observation[i] = home_[i];
      observation[29 + i] = 0.0F;
      observation[67 + i] = state_.q[i] - home_[i];
      observation[96 + i] = state_.dq[i];
      observation[125 + i] = last_action_[i];
    }
    observation[58] = orientation(0, 0);
    observation[59] = orientation(0, 1);
    observation[60] = orientation(1, 0);
    observation[61] = orientation(1, 1);
    observation[62] = orientation(2, 0);
    observation[63] = orientation(2, 1);
    for (size_t i = 0; i < 3; ++i)
    {
      observation[64 + i] = state_.gyroscope[i];
    }
    for (float &value : observation)
    {
      value = std::clamp(value, -100.0F, 100.0F);
    }
    return observation;
  }

  void fill_safety_observation(
      std::array<float, kSafeTrackingObservationSize> &observation,
      size_t frame,
      const Eigen::Vector3d &relative_anchor_position,
      const Eigen::Quaterniond &relative_anchor_quaternion)
  {
    if (!safety_enabled_)
    {
      return;
    }

    const bool any_active =
        have_root_state_ && have_scene_ &&
        (scene_.box_active || scene_.cylinder_active);
    if (!any_active)
    {
      safety_initialized_ = false;
      return;
    }

    Eigen::Quaterniond root_quaternion(
        root_state_.quaternion[0], root_state_.quaternion[1],
        root_state_.quaternion[2], root_state_.quaternion[3]);
    if (root_quaternion.norm() < 1.0e-6)
    {
      root_quaternion = Eigen::Quaterniond::Identity();
    }
    root_quaternion.normalize();
    const Eigen::Vector3d root_position(
        root_state_.position[0], root_state_.position[1],
        root_state_.position[2]);

    std::array<Eigen::Vector3d, kNumSpheres> sphere_position_b;
    std::array<Eigen::Vector3d, kNumSpheres> sphere_position_w;
    for (size_t i = 0; i < kNumSpheres; ++i)
    {
      const double *position = data_->xpos + 3 * sphere_body_ids_[i];
      const double *quaternion = data_->xquat + 4 * sphere_body_ids_[i];
      const Eigen::Quaterniond body_quaternion(
          quaternion[0], quaternion[1], quaternion[2], quaternion[3]);
      sphere_position_b[i] =
          Eigen::Vector3d(position[0], position[1], position[2]) +
          body_quaternion * Eigen::Vector3d(
              kSphereCenters[i][0],
              kSphereCenters[i][1],
              kSphereCenters[i][2]);
      sphere_position_w[i] =
          root_position + root_quaternion * sphere_position_b[i];
      if (safety_initialized_)
      {
        sphere_velocity_[i] =
            kVelocityEma *
                (sphere_position_w[i] - previous_sphere_position_w_[i]) *
                motion_.fps +
            (1.0 - kVelocityEma) * sphere_velocity_[i];
      }
      else
      {
        sphere_velocity_[i].setZero();
      }
    }

    const Eigen::Vector2d cylinder_position_w(
        scene_.cylinder_center.x,
        scene_.cylinder_center.y);
    if (safety_initialized_ && previous_cylinder_active_ &&
        scene_.cylinder_active)
    {
      cylinder_velocity_ =
          kVelocityEma *
              (cylinder_position_w - previous_cylinder_position_w_) *
              motion_.fps +
          (1.0 - kVelocityEma) * cylinder_velocity_;
    }
    else
    {
      cylinder_velocity_.setZero();
    }

    const size_t anchor_position_offset = 3 * frame;
    const Eigen::Vector3d reference_anchor_position =
        Eigen::Vector3d(
            motion_.anchor_position[anchor_position_offset],
            motion_.anchor_position[anchor_position_offset + 1],
            motion_.anchor_position[anchor_position_offset + 2]);
    const size_t anchor_quaternion_offset = 4 * frame;
    const Eigen::Quaterniond reference_anchor_quaternion =
        Eigen::Quaterniond(
            motion_.anchor_quaternion[anchor_quaternion_offset],
            motion_.anchor_quaternion[anchor_quaternion_offset + 1],
            motion_.anchor_quaternion[anchor_quaternion_offset + 2],
            motion_.anchor_quaternion[anchor_quaternion_offset + 3]);
    const Eigen::Vector3d robot_anchor_position =
        root_position + root_quaternion * relative_anchor_position;
    const Eigen::Quaterniond robot_anchor_quaternion =
        root_quaternion * relative_anchor_quaternion;
    Eigen::Vector3d delta_position = robot_anchor_position;
    delta_position.z() = reference_anchor_position.z();
    const Eigen::Quaterniond delta_yaw = yaw_quaternion(
        robot_anchor_quaternion * reference_anchor_quaternion.conjugate());
    const std::array<size_t, 2> lookahead_steps = {
        static_cast<size_t>(std::round(0.5 * motion_.fps)),
        static_cast<size_t>(std::round(1.0 * motion_.fps)),
    };

    for (size_t sphere = 0; sphere < kNumSpheres; ++sphere)
    {
      const ProximityMetrics metrics = proximity_metrics(
          sphere_position_w[sphere],
          sphere_velocity_[sphere],
          kSphereRadii[sphere],
          cylinder_position_w,
          cylinder_velocity_,
          scene_.cylinder_radius,
          scene_.cylinder_active,
          scene_.box,
          scene_.box_active);
      const Eigen::Vector3d gradient_b =
          root_quaternion.conjugate() * metrics.gradient;
      const size_t offset = kSafetyOffset + 7 * sphere;
      observation[offset] = metrics.value;
      observation[offset + 1] = metrics.rate;
      observation[offset + 2] = gradient_b.x();
      observation[offset + 3] = gradient_b.y();
      observation[offset + 4] = gradient_b.z();

      for (size_t horizon = 0; horizon < lookahead_steps.size(); ++horizon)
      {
        const size_t target = std::min(
            frame + lookahead_steps[horizon],
            static_cast<size_t>(motion_.frames - 1));
        const size_t sphere_offset = (target * kNumSpheres + sphere) * 3;
        const Eigen::Vector3d reference_sphere =
            Eigen::Vector3d(
                motion_.sphere_position[sphere_offset],
                motion_.sphere_position[sphere_offset + 1],
                motion_.sphere_position[sphere_offset + 2]);
        const Eigen::Vector3d future_world =
            delta_position +
            delta_yaw * (reference_sphere - reference_anchor_position);
        observation[offset + 5 + horizon] = proximity_metrics(
            future_world,
            Eigen::Vector3d::Zero(),
            kSphereRadii[sphere],
            cylinder_position_w,
            cylinder_velocity_,
            scene_.cylinder_radius,
            scene_.cylinder_active,
            scene_.box,
            scene_.box_active).value;
      }
    }

    previous_sphere_position_w_ = sphere_position_w;
    previous_cylinder_position_w_ = cylinder_position_w;
    previous_cylinder_active_ = scene_.cylinder_active;
    safety_initialized_ = true;
  }

  Ort::Env ort_env_;
  Ort::SessionOptions session_options_;
  Ort::MemoryInfo memory_info_;
  PolicySession tracking_policy_;
  PolicySession recovery_policy_;

  mjModel *model_ = nullptr;
  mjData *data_ = nullptr;
  int anchor_body_id_ = -1;
  std::array<int, kNumSpheres> sphere_body_ids_{};
  Motion motion_{};

  std::array<double, kNumJoints> home_{};
  std::array<double, kNumJoints> action_scale_{};
  std::array<double, kNumJoints> kp_{};
  std::array<double, kNumJoints> kd_{};
  std::array<float, kNumJoints> last_action_{};
  Eigen::Quaterniond home_anchor_quaternion_;
  g1_control_msgs::msg::RobotState state_;
  g1_control_msgs::msg::FrameState root_state_;
  g1_control_msgs::msg::SafetyScene scene_;
  std::array<Eigen::Vector3d, kNumSpheres> previous_sphere_position_w_;
  std::array<Eigen::Vector3d, kNumSpheres> sphere_velocity_;
  Eigen::Vector2d previous_cylinder_position_w_ = Eigen::Vector2d::Zero();
  Eigen::Vector2d cylinder_velocity_ = Eigen::Vector2d::Zero();
  bool previous_cylinder_active_ = false;
  Eigen::Quaterniond tracking_yaw_offset_ = Eigen::Quaterniond::Identity();

  rclcpp::Subscription<g1_control_msgs::msg::RobotState>::SharedPtr state_sub_;
  rclcpp::Subscription<g1_control_msgs::msg::FrameState>::SharedPtr
  root_state_sub_;
  rclcpp::Subscription<g1_control_msgs::msg::SafetyScene>::SharedPtr scene_sub_;
  rclcpp::Subscription<std_msgs::msg::Bool>::SharedPtr enable_sub_;
  rclcpp::Subscription<std_msgs::msg::Bool>::SharedPtr recovery_sub_;
  rclcpp::Subscription<std_msgs::msg::Empty>::SharedPtr reset_sub_;
  rclcpp::Publisher<g1_control_msgs::msg::RobotCommand>::SharedPtr command_pub_;
  rclcpp::Publisher<std_msgs::msg::Bool>::SharedPtr policy_ready_pub_;
  rclcpp::TimerBase::SharedPtr timer_;
  rclcpp::TimerBase::SharedPtr ready_timer_;
  size_t motion_start_frame_ = 0;
  size_t frame_ = 0;
  bool have_state_ = false;
  bool have_root_state_ = false;
  bool have_scene_ = false;
  bool safety_initialized_ = false;
  bool tracking_yaw_initialized_ = false;
  bool recovery_mode_ = false;
  bool safety_enabled_ = true;
  bool enabled_ = false;
};

int main(int argc, char **argv)
{
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<OnnxPolicyNode>());
  rclcpp::shutdown();
  return 0;
}
