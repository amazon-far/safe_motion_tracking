#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <functional>
#include <stdexcept>
#include <string>
#include <utility>

#include <diagnostic_msgs/msg/diagnostic_status.hpp>
#include <g1_control_msgs/msg/robot_command.hpp>
#include <g1_control_msgs/msg/robot_state.hpp>
#include <mujoco/mujoco.h>
#include <rclcpp/rclcpp.hpp>
#include <std_msgs/msg/bool.hpp>
#include <std_msgs/msg/empty.hpp>
#include <std_msgs/msg/string.hpp>
#include <unitree_hg/msg/low_state.hpp>

namespace
{
constexpr size_t kNumJoints = 29;
constexpr uint16_t kSelect = 1U << 3;
constexpr uint16_t kA = 1U << 8;
constexpr uint16_t kB = 1U << 9;

enum class State
{
  kWaiting,
  kIdle,
  kMovingHome,
  kStartingStand,
  kStanding,
  kRunning,
  kKilled,
};
}  // namespace

class StateMachineNode : public rclcpp::Node
{
public:
  StateMachineNode()
  : Node("state_machine_node")
  {
    const auto model_path =
        declare_parameter<std::string>("model_path", DEFAULT_MODEL_PATH);
    move_duration_ = declare_parameter<double>("move_to_home_duration", 3.0);
    stand_delay_ = declare_parameter<double>("stand_release_delay", 0.5);
    policy_ready_timeout_ =
        declare_parameter<double>("policy_ready_timeout", 1.0);
    const auto control_rate = declare_parameter<double>("control_rate", 50.0);
    if (move_duration_ <= 0.0 || stand_delay_ < 0.0 ||
        policy_ready_timeout_ <= 0.0 || control_rate <= 0.0)
    {
      throw std::runtime_error("State machine durations and rate are invalid");
    }
    load_home(model_path);

    auto qos = rclcpp::QoS(rclcpp::KeepLast(1)).best_effort().durability_volatile();
    auto reliable = rclcpp::QoS(rclcpp::KeepLast(1)).reliable().durability_volatile();
    auto latched = rclcpp::QoS(rclcpp::KeepLast(1)).reliable().transient_local();

    robot_state_sub_ = create_subscription<g1_control_msgs::msg::RobotState>(
        "/g1_control/robot_state", qos,
        [this](g1_control_msgs::msg::RobotState::SharedPtr msg)
        {
          robot_state_ = *msg;
          have_robot_state_ = true;
        });
    low_state_sub_ = create_subscription<unitree_hg::msg::LowState>(
        "/lowstate", qos,
        [this](unitree_hg::msg::LowState::SharedPtr msg)
        {
          const uint16_t keys =
              static_cast<uint16_t>(msg->wireless_remote[2]) |
              (static_cast<uint16_t>(msg->wireless_remote[3]) << 8);
          const uint16_t pressed = keys & ~previous_keys_;
          previous_keys_ = keys;
          start_requested_ |= (pressed & kA) != 0;
          stand_requested_ |= (pressed & kB) != 0;
          estop_requested_ |= (pressed & kSelect) != 0;
        });
    start_sub_ = create_subscription<std_msgs::msg::Empty>(
        "/g1_control/start", reliable,
        [this](std_msgs::msg::Empty::SharedPtr) { start_requested_ = true; });
    stand_sub_ = create_subscription<std_msgs::msg::Empty>(
        "/g1_control/stand", reliable,
        [this](std_msgs::msg::Empty::SharedPtr) { stand_requested_ = true; });
    policy_ready_sub_ = create_subscription<std_msgs::msg::Bool>(
        "/g1_control/policy_ready", reliable,
        [this](std_msgs::msg::Bool::SharedPtr msg)
        {
          have_policy_ready_ = msg->data;
          if (msg->data)
          {
            last_policy_ready_ = std::chrono::steady_clock::now();
          }
        });
    reset_sub_ = create_subscription<std_msgs::msg::Empty>(
        "/g1_control/reset", reliable,
        [this](std_msgs::msg::Empty::SharedPtr) { reset(); });
    estop_sub_ = create_subscription<std_msgs::msg::Empty>(
        "/g1_control/emergency_stop", reliable,
        [this](std_msgs::msg::Empty::SharedPtr)
        {
          if (state_ != State::kKilled)
          {
            kill(false);
          }
        });
    hardware_status_sub_ =
        create_subscription<diagnostic_msgs::msg::DiagnosticStatus>(
            "/g1_control/operation_status", latched,
            [this](diagnostic_msgs::msg::DiagnosticStatus::SharedPtr msg)
            {
              if (msg->level >= diagnostic_msgs::msg::DiagnosticStatus::ERROR)
              {
                if (state_ != State::kKilled)
                {
                  kill(false);
                }
              }
            });

    command_pub_ = create_publisher<g1_control_msgs::msg::RobotCommand>(
        "/g1_control/robot_command", qos);
    policy_enabled_pub_ = create_publisher<std_msgs::msg::Bool>(
        "/g1_control/policy_enabled", latched);
    policy_stand_pub_ = create_publisher<std_msgs::msg::Bool>(
        "/g1_control/policy_stand", latched);
    gantry_pub_ = create_publisher<std_msgs::msg::Bool>(
        "/g1_control/sim_gantry", latched);
    estop_pub_ = create_publisher<std_msgs::msg::Empty>(
        "/g1_control/emergency_stop", reliable);
    state_pub_ = create_publisher<std_msgs::msg::String>(
        "/g1_control/state", latched);

    reset();
    const auto period = std::chrono::duration<double>(1.0 / control_rate);
    timer_ = create_wall_timer(
        std::chrono::duration_cast<std::chrono::nanoseconds>(period),
        std::bind(&StateMachineNode::step, this));

    RCLCPP_INFO(
        get_logger(),
        "Controls: A or /g1_control/start runs; B or /g1_control/stand "
        "engages stand recovery; SELECT is emergency stop");
  }

private:
  void load_home(const std::string &path)
  {
    char error[1024] = {};
    mjModel *model = mj_loadXML(path.c_str(), nullptr, error, sizeof(error));
    if (model == nullptr)
    {
      throw std::runtime_error(error);
    }
    const int home_id = mj_name2id(model, mjOBJ_KEY, "home");
    if (model->nu != static_cast<int>(kNumJoints) || home_id < 0)
    {
      mj_deleteModel(model);
      throw std::runtime_error("Model must contain 29 actuators and home keyframe");
    }
    for (size_t i = 0; i < kNumJoints; ++i)
    {
      home_[i] = model->key_qpos[home_id * model->nq + 7 + i];
      kp_[i] = model->actuator_gainprm[i * mjNGAIN];
      kd_[i] = -model->actuator_biasprm[i * mjNBIAS + 2];
    }
    mj_deleteModel(model);
  }

  void reset()
  {
    state_ = State::kWaiting;
    have_robot_state_ = false;
    have_policy_ready_ = false;
    start_requested_ = false;
    stand_requested_ = false;
    estop_requested_ = false;
    previous_keys_ = 0;
    publish_bool(policy_enabled_pub_, false);
    publish_bool(policy_stand_pub_, true);
    publish_bool(gantry_pub_, true);
    publish_state("waiting");
  }

  void step()
  {
    const bool start = std::exchange(start_requested_, false);
    const bool stand = std::exchange(stand_requested_, false);
    const bool estop = std::exchange(estop_requested_, false);

    if (estop && state_ != State::kKilled)
    {
      kill(true);
      return;
    }
    if (state_ == State::kKilled)
    {
      return;
    }
    if (!policy_ready())
    {
      if (state_ != State::kWaiting)
      {
        RCLCPP_ERROR(get_logger(), "Policy node lost; emergency stop");
        kill(true);
      }
      return;
    }
    if (!have_robot_state_)
    {
      return;
    }
    if (state_ == State::kWaiting)
    {
      transition(State::kIdle, "idle");
      RCLCPP_INFO(
          get_logger(), "Robot and policies ready. Press A to move to home");
      return;
    }

    if (state_ == State::kIdle && start)
    {
      for (size_t i = 0; i < kNumJoints; ++i)
      {
        move_start_[i] = robot_state_.q[i];
      }
      transition_start_ns_ = now().nanoseconds();
      transition(State::kMovingHome, "moving_home");
      return;
    }

    if (state_ == State::kMovingHome)
    {
      const double blend = std::clamp(
          elapsed() / move_duration_, 0.0, 1.0);
      publish_home_command(blend);
      if (blend >= 1.0)
      {
        publish_bool(policy_stand_pub_, true);
        publish_bool(policy_enabled_pub_, true);
        transition_start_ns_ = now().nanoseconds();
        transition(State::kStartingStand, "starting_stand");
      }
      return;
    }

    if (state_ == State::kStartingStand)
    {
      if (elapsed() >= stand_delay_)
      {
        publish_bool(gantry_pub_, false);
        transition(State::kStanding, "standing");
        RCLCPP_INFO(
            get_logger(),
            "Stand-recovery policy active. Press A to run the motion");
      }
      return;
    }

    if (state_ == State::kStanding)
    {
      if (start)
      {
        publish_bool(policy_stand_pub_, false);
        transition(State::kRunning, "running");
      }
      return;
    }

    if (state_ == State::kRunning && stand)
    {
      publish_bool(policy_stand_pub_, true);
      transition(State::kStanding, "standing");
      RCLCPP_INFO(get_logger(), "Stand-recovery policy engaged");
    }
  }

  void publish_home_command(double blend)
  {
    g1_control_msgs::msg::RobotCommand command;
    for (size_t i = 0; i < kNumJoints; ++i)
    {
      command.q[i] = move_start_[i] + blend * (home_[i] - move_start_[i]);
      command.kp[i] = kp_[i];
      command.kd[i] = kd_[i];
    }
    command_pub_->publish(command);
  }

  void kill(bool publish_estop)
  {
    publish_bool(policy_enabled_pub_, false);
    publish_bool(gantry_pub_, true);
    if (publish_estop)
    {
      estop_pub_->publish(std_msgs::msg::Empty());
    }
    transition(State::kKilled, "killed");
    RCLCPP_ERROR(get_logger(), "Emergency stop");
  }

  double elapsed() const
  {
    return (now().nanoseconds() - transition_start_ns_) * 1.0e-9;
  }

  bool policy_ready() const
  {
    if (!have_policy_ready_ ||
        count_publishers("/g1_control/policy_ready") == 0)
    {
      return false;
    }
    const double age = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - last_policy_ready_).count();
    return age <= policy_ready_timeout_;
  }

  void transition(State state, const std::string &name)
  {
    state_ = state;
    publish_state(name);
  }

  void publish_state(const std::string &name)
  {
    std_msgs::msg::String message;
    message.data = name;
    state_pub_->publish(message);
  }

  static void publish_bool(
      const rclcpp::Publisher<std_msgs::msg::Bool>::SharedPtr &publisher,
      bool value)
  {
    std_msgs::msg::Bool message;
    message.data = value;
    publisher->publish(message);
  }

  State state_ = State::kWaiting;
  g1_control_msgs::msg::RobotState robot_state_;
  std::array<double, kNumJoints> home_{};
  std::array<double, kNumJoints> kp_{};
  std::array<double, kNumJoints> kd_{};
  std::array<double, kNumJoints> move_start_{};
  double move_duration_ = 3.0;
  double stand_delay_ = 0.5;
  double policy_ready_timeout_ = 1.0;
  int64_t transition_start_ns_ = 0;
  std::chrono::steady_clock::time_point last_policy_ready_{};
  uint16_t previous_keys_ = 0;
  bool have_robot_state_ = false;
  bool have_policy_ready_ = false;
  bool start_requested_ = false;
  bool stand_requested_ = false;
  bool estop_requested_ = false;

  rclcpp::Subscription<g1_control_msgs::msg::RobotState>::SharedPtr
  robot_state_sub_;
  rclcpp::Subscription<unitree_hg::msg::LowState>::SharedPtr low_state_sub_;
  rclcpp::Subscription<std_msgs::msg::Empty>::SharedPtr start_sub_;
  rclcpp::Subscription<std_msgs::msg::Empty>::SharedPtr stand_sub_;
  rclcpp::Subscription<std_msgs::msg::Bool>::SharedPtr policy_ready_sub_;
  rclcpp::Subscription<std_msgs::msg::Empty>::SharedPtr reset_sub_;
  rclcpp::Subscription<std_msgs::msg::Empty>::SharedPtr estop_sub_;
  rclcpp::Subscription<diagnostic_msgs::msg::DiagnosticStatus>::SharedPtr
  hardware_status_sub_;
  rclcpp::Publisher<g1_control_msgs::msg::RobotCommand>::SharedPtr command_pub_;
  rclcpp::Publisher<std_msgs::msg::Bool>::SharedPtr policy_enabled_pub_;
  rclcpp::Publisher<std_msgs::msg::Bool>::SharedPtr policy_stand_pub_;
  rclcpp::Publisher<std_msgs::msg::Bool>::SharedPtr gantry_pub_;
  rclcpp::Publisher<std_msgs::msg::Empty>::SharedPtr estop_pub_;
  rclcpp::Publisher<std_msgs::msg::String>::SharedPtr state_pub_;
  rclcpp::TimerBase::SharedPtr timer_;
};

int main(int argc, char **argv)
{
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<StateMachineNode>());
  rclcpp::shutdown();
  return 0;
}
