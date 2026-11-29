#include <chrono>
#include <stdexcept>
#include <string>

#include <geometry_msgs/msg/pose_stamped.hpp>
#include <rclcpp/rclcpp.hpp>

#include <g1_control_msgs/msg/frame_state.hpp>
#include <g1_control_msgs/msg/safety_scene.hpp>

using namespace std::chrono_literals;

class MocapNode : public rclcpp::Node
{
public:
  MocapNode()
  : Node("mocap_node")
  {
    const auto pelvis_topic = declare_parameter<std::string>(
        "pelvis_topic", "/vrpn_mocap/pelvis/pose");
    const auto cylinder_topic = declare_parameter<std::string>(
        "cylinder_topic", "/vrpn_mocap/cylinder/pose");
    scene_.cylinder_radius =
        declare_parameter<double>("cylinder_radius", 0.2);
    scene_.box = {
        declare_parameter<double>("workspace_xmin", -1.5),
        declare_parameter<double>("workspace_xmax", 1.5),
        declare_parameter<double>("workspace_ymin", -2.5),
        declare_parameter<double>("workspace_ymax", 1.5),
    };
    scene_.box_active = true;
    if (scene_.cylinder_radius <= 0.0)
    {
      throw std::runtime_error("cylinder_radius must be positive");
    }
    if (scene_.box[0] >= scene_.box[1] || scene_.box[2] >= scene_.box[3])
    {
      throw std::runtime_error(
              "workspace bounds must satisfy xmin < xmax and ymin < ymax");
    }

    auto qos = rclcpp::QoS(rclcpp::KeepLast(1)).best_effort().durability_volatile();
    root_pub_ = create_publisher<g1_control_msgs::msg::FrameState>(
        "/g1_control/root_state", qos);
    scene_pub_ = create_publisher<g1_control_msgs::msg::SafetyScene>(
        "/g1_control/safety_scene", qos);
    pelvis_sub_ = create_subscription<geometry_msgs::msg::PoseStamped>(
        pelvis_topic, qos,
        [this](geometry_msgs::msg::PoseStamped::SharedPtr msg)
        {
          g1_control_msgs::msg::FrameState state;
          state.position = {
              msg->pose.position.x,
              msg->pose.position.y,
              msg->pose.position.z};
          state.quaternion = {
              msg->pose.orientation.w,
              msg->pose.orientation.x,
              msg->pose.orientation.y,
              msg->pose.orientation.z};
          root_pub_->publish(state);
        });
    cylinder_sub_ = create_subscription<geometry_msgs::msg::PoseStamped>(
        cylinder_topic, qos,
        [this](geometry_msgs::msg::PoseStamped::SharedPtr msg)
        {
          scene_.cylinder_center = msg->pose.position;
          scene_.cylinder_active = true;
          scene_pub_->publish(scene_);
        });
    scene_timer_ = create_wall_timer(
        50ms, [this]() { scene_pub_->publish(scene_); });
  }

private:
  g1_control_msgs::msg::SafetyScene scene_;
  rclcpp::Subscription<geometry_msgs::msg::PoseStamped>::SharedPtr pelvis_sub_;
  rclcpp::Subscription<geometry_msgs::msg::PoseStamped>::SharedPtr cylinder_sub_;
  rclcpp::Publisher<g1_control_msgs::msg::FrameState>::SharedPtr root_pub_;
  rclcpp::Publisher<g1_control_msgs::msg::SafetyScene>::SharedPtr scene_pub_;
  rclcpp::TimerBase::SharedPtr scene_timer_;
};

int main(int argc, char **argv)
{
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<MocapNode>());
  rclcpp::shutdown();
  return 0;
}
