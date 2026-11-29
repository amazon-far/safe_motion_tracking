#include <chrono>
#include <iostream>
#include <optional>
#include <sstream>
#include <string>
#include <vector>

#include <rclcpp/rclcpp.hpp>
#include <std_msgs/msg/bool.hpp>
#include <std_msgs/msg/string.hpp>
#include <unistd.h>

namespace
{
constexpr const char *kStartCommand =
    "ros2 topic pub --once /g1_control/start std_msgs/msg/Empty \"{}\"";
constexpr const char *kStandCommand =
    "ros2 topic pub --once /g1_control/stand std_msgs/msg/Empty \"{}\"";
constexpr const char *kResetCommand =
    "ros2 topic pub --once /g1_control/reset std_msgs/msg/Empty \"{}\"";
constexpr const char *kEstopCommand =
    "ros2 topic pub --once /g1_control/emergency_stop std_msgs/msg/Empty \"{}\"";

const std::vector<std::string> kNormalStates = {
    "waiting",
    "idle",
    "moving_home",
    "starting_stand",
    "standing",
    "running",
};

std::string display_name(const std::string &state)
{
  std::string result = state;
  for (char &character : result)
  {
    if (character == '_')
    {
      character = ' ';
    }
    else if (character >= 'a' && character <= 'z')
    {
      character = static_cast<char>(character - 'a' + 'A');
    }
  }
  return result;
}
}  // namespace

class StateVisualizerNode : public rclcpp::Node
{
public:
  StateVisualizerNode()
  : Node("state_visualizer_node")
  {
    use_ansi_ = declare_parameter<bool>(
        "use_ansi", ::isatty(STDOUT_FILENO) != 0);

    const auto latched =
        rclcpp::QoS(rclcpp::KeepLast(1)).reliable().transient_local();
    state_sub_ = create_subscription<std_msgs::msg::String>(
        "/g1_control/state", latched,
        [this](std_msgs::msg::String::SharedPtr message)
        {
          state_ = message->data;
          render();
        });
    policy_enabled_sub_ = create_subscription<std_msgs::msg::Bool>(
        "/g1_control/policy_enabled", latched,
        [this](std_msgs::msg::Bool::SharedPtr message)
        {
          policy_enabled_ = message->data;
          render();
        });
    policy_stand_sub_ = create_subscription<std_msgs::msg::Bool>(
        "/g1_control/policy_stand", latched,
        [this](std_msgs::msg::Bool::SharedPtr message)
        {
          policy_stand_ = message->data;
          render();
        });
    const auto heartbeat =
        rclcpp::QoS(rclcpp::KeepLast(1)).reliable().durability_volatile();
    policy_ready_sub_ = create_subscription<std_msgs::msg::Bool>(
        "/g1_control/policy_ready", heartbeat,
        [this](std_msgs::msg::Bool::SharedPtr message)
        {
          have_policy_ready_ = message->data;
          if (message->data)
          {
            last_policy_ready_ = std::chrono::steady_clock::now();
          }
          render();
        });

    timer_ = create_wall_timer(
        std::chrono::seconds(1), [this]() { render(); });
    render();
  }

  ~StateVisualizerNode() override
  {
    if (use_ansi_)
    {
      std::cout << "\033[?25h\n" << std::flush;
    }
  }

private:
  std::string emphasize(const std::string &text) const
  {
    if (!use_ansi_)
    {
      return "[" + text + "]";
    }
    return "\033[1;7m " + text + " \033[0m";
  }

  std::string state_flow() const
  {
    std::ostringstream output;
    for (size_t index = 0; index < kNormalStates.size(); ++index)
    {
      if (index > 0)
      {
        output << (index == kNormalStates.size() - 1 ? " <-> " : " -> ");
      }
      const std::string label = display_name(kNormalStates[index]);
      output << (state_ == kNormalStates[index] ? emphasize(label) : label);
    }
    return output.str();
  }

  std::string policy_status() const
  {
    if (!policy_enabled_.has_value())
    {
      return "unknown";
    }

    const std::string mode =
        !policy_stand_.has_value()
            ? "unknown mode"
            : (*policy_stand_ ? "stand recovery" : "motion tracking");
    return *policy_enabled_ ? "enabled, " + mode : "disabled, " + mode + " requested";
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
    return age <= 1.0;
  }

  void append_next_action(std::ostringstream &output) const
  {
    output << "\nNext action\n";
    if (state_.empty())
    {
      output << "  Waiting for the state machine publisher.\n";
    }
    else if (state_ == "waiting")
    {
      output << "  Waiting for robot state and policy readiness; "
                "IDLE follows automatically.\n";
    }
    else if (state_ == "idle")
    {
      output << "  Move the robot to its home pose.\n"
             << "  Controller: A\n"
             << "  Terminal:   " << kStartCommand << "\n";
    }
    else if (state_ == "moving_home")
    {
      output << "  Moving to home; STARTING STAND follows automatically.\n";
    }
    else if (state_ == "starting_stand")
    {
      output << "  Starting stand recovery and releasing the gantry; "
                "STANDING follows automatically.\n";
    }
    else if (state_ == "standing")
    {
      output << "  Start motion tracking.\n"
             << "  Controller: A\n"
             << "  Terminal:   " << kStartCommand << "\n";
    }
    else if (state_ == "running")
    {
      output << "  Continue running, or return to stand recovery.\n"
             << "  Controller: B\n"
             << "  Terminal:   " << kStandCommand << "\n";
    }
    else if (state_ == "killed")
    {
      output << "  Commands are inhibited. Reset only after resolving the stop cause.\n"
             << "  Terminal:   " << kResetCommand << "\n";
    }
    else
    {
      output << "  Unknown state; inspect /g1_control/state before commanding motion.\n";
    }
  }

  std::string screen() const
  {
    const bool connected = count_publishers("/g1_control/state") > 0;
    std::ostringstream output;
    output << "SAFE TRACKING DEPLOYMENT\n"
           << "========================\n\n"
           << "State machine: " << (connected ? "connected" : "not connected") << "\n"
           << "Current state: "
           << (state_.empty() ? "UNKNOWN" : emphasize(display_name(state_))) << "\n"
           << "Policy node:   " << (policy_ready() ? "ready" : "NOT READY") << "\n"
           << "Policy mode:   " << policy_status() << "\n\n"
           << "Flow\n"
           << "  " << state_flow() << "\n"
           << "  Any state -- emergency stop or hardware error --> "
           << (state_ == "killed" ? emphasize("KILLED") : "KILLED") << "\n";

    append_next_action(output);
    output << "\nAlways available\n"
           << "  Emergency stop: SELECT\n"
           << "  Terminal:       " << kEstopCommand << "\n"
           << "  Reset:           " << kResetCommand << "\n";
    return output.str();
  }

  void render()
  {
    const std::string next_screen = screen();
    if (next_screen == previous_screen_)
    {
      return;
    }
    previous_screen_ = next_screen;

    if (use_ansi_)
    {
      std::cout << "\033[?25l\033[2J\033[H" << next_screen << std::flush;
    }
    else
    {
      std::cout << next_screen << "\n---\n" << std::flush;
    }
  }

  bool use_ansi_ = false;
  std::string state_;
  std::string previous_screen_;
  std::optional<bool> policy_enabled_;
  std::optional<bool> policy_stand_;
  std::chrono::steady_clock::time_point last_policy_ready_{};
  bool have_policy_ready_ = false;
  rclcpp::Subscription<std_msgs::msg::String>::SharedPtr state_sub_;
  rclcpp::Subscription<std_msgs::msg::Bool>::SharedPtr policy_enabled_sub_;
  rclcpp::Subscription<std_msgs::msg::Bool>::SharedPtr policy_stand_sub_;
  rclcpp::Subscription<std_msgs::msg::Bool>::SharedPtr policy_ready_sub_;
  rclcpp::TimerBase::SharedPtr timer_;
};

int main(int argc, char **argv)
{
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<StateVisualizerNode>());
  rclcpp::shutdown();
  return 0;
}
