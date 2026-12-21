#include <franka_example_controllers/joint_position_example_controller_topic.h>  

#include <cmath>

#include <controller_interface/controller_base.h>
#include <hardware_interface/hardware_interface.h>
#include <hardware_interface/joint_command_interface.h>
#include <pluginlib/class_list_macros.h>
#include <ros/ros.h>
#include <sensor_msgs/JointState.h>

namespace franka_example_controllers {

bool JointPositionExampleTopicController::init(hardware_interface::RobotHW* robot_hardware,
                                          ros::NodeHandle& node_handle) {
  position_joint_interface_ = robot_hardware->get<hardware_interface::PositionJointInterface>();
  if (position_joint_interface_ == nullptr) {
    ROS_ERROR(
        "JointPositionExampleTopicController: Error getting position joint interface from hardware!");
    return false;
  }

  std::vector<std::string> joint_names;
  if (!node_handle.getParam("joint_names", joint_names)) {
    ROS_ERROR("JointPositionExampleTopicController: Could not parse joint names");
  }
  if (joint_names.size() != 7) {
    ROS_ERROR_STREAM("JointPositionExampleTopicController: Wrong number of joint names, got "
                     << joint_names.size() << " instead of 7 names!");
    return false;
  }

  position_joint_handles_.resize(7);
  for (size_t i = 0; i < 7; ++i) {
    try {
      position_joint_handles_[i] = position_joint_interface_->getHandle(joint_names[i]);
    } catch (const hardware_interface::HardwareInterfaceException& e) {
      ROS_ERROR_STREAM(
          "JointPositionExampleTopicController: Exception getting joint handles: " << e.what());
      return false;
    }
  }

  sub_joint_angle_ = node_handle.subscribe("joint_angle_lmd", 20, &JointPositionExampleTopicController::jointAngleCallback, this,
      ros::TransportHints().reliable().tcpNoDelay());

  ROS_INFO("joint position init finished");
  return true;
}

void JointPositionExampleTopicController::starting(const ros::Time&  ) {
  for (size_t i = 0; i < 7; ++i) {
    initial_pose_[i] = position_joint_handles_[i].getPosition();
    target_pose_[i] = initial_pose_[i];  
  }
  elapsed_time_ = ros::Duration(0.0);  
  duration_ = ros::Duration(5.0);  
}

void JointPositionExampleTopicController::update(const ros::Time&  ,
                                            const ros::Duration& period) {
  elapsed_time_ += period;

  double t = std::min(1.0, elapsed_time_.toSec() / duration_.toSec());

  for (size_t i = 0; i < 7; ++i) {
    double interpolated_angle = computeCubicInterpolation(initial_pose_[i], target_pose_[i], t);
    position_joint_handles_[i].setCommand(interpolated_angle);  
  }
}

void JointPositionExampleTopicController::jointAngleCallback(const sensor_msgs::JointState& msg) {
  ROS_INFO("Callback triggered");
  ROS_INFO("Message received: Position size = %zu", msg.position.size());
  if (msg.position.size() == 7) {

    for (size_t i = 0; i < 7; ++i) {
      ROS_INFO("Joint %zu: %f", i, msg.position[i]);
      initial_pose_[i] = position_joint_handles_[i].getPosition();  
      target_pose_[i] = msg.position[i];  
    }
    elapsed_time_ = ros::Duration(0.0);  

    duration_ = ros::Duration(5.0);  
    ROS_INFO("duration_=%lf", duration_);
  } else {
    ROS_WARN("Received joint state message does not contain exactly 7 positions.");
  }
}

double JointPositionExampleTopicController::computeCubicInterpolation(double start_angle, double target_angle, double t) {

  return start_angle + (target_angle - start_angle) * (10 * pow(t, 3) - 15 * pow(t, 4) + 6 * pow(t, 5));
}

}  

PLUGINLIB_EXPORT_CLASS(franka_example_controllers::JointPositionExampleTopicController,
                       controller_interface::ControllerBase)
