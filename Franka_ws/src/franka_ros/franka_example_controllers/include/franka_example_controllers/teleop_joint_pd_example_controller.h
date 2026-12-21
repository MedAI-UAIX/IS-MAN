#pragma once

#include <franka_example_controllers/teleop_paramConfig.h>
#include <franka_hw/franka_state_interface.h>
#include <franka_hw/trigger_rate.h>

#include <control_msgs/GripperCommandAction.h>
#include <controller_interface/multi_interface_controller.h>
#include <dynamic_reconfigure/server.h>
#include <hardware_interface/joint_command_interface.h>
#include <hardware_interface/robot_hw.h>
#include <realtime_tools/realtime_publisher.h>
#include <ros/ros.h>
#include <sensor_msgs/JointState.h>
#include <std_msgs/Float64.h>

#include <Eigen/Dense>
#include <memory>
#include <mutex>
#include <vector>

namespace franka_example_controllers {

class TeleopJointPDExampleController : public controller_interface::MultiInterfaceController<
                                           hardware_interface::EffortJointInterface,
                                           franka_hw::FrankaStateInterface> {
 public:

  bool init(hardware_interface::RobotHW* robot_hw, ros::NodeHandle& node_handle) override;

  void starting(const ros::Time&  ) override;

  void update(const ros::Time&  , const ros::Duration& period) override;

 private:
  using Vector6d = Eigen::Matrix<double, 6, 1>;
  using Vector7d = Eigen::Matrix<double, 7, 1>;
  using Matrix7d = Eigen::Matrix<double, 7, 7>;

  struct FrankaDataContainer {
    std::unique_ptr<franka_hw::FrankaStateHandle> state_handle;
    std::vector<hardware_interface::JointHandle> joint_handles;

    Vector7d tau_target;       
    Vector7d tau_target_last;  
    Vector7d q;                
    Vector7d dq;               

    double f_ext_norm;  
    double contact;     
    double contact_ramp_increase{0.3};  
    double contact_force_threshold;     
  };

  FrankaDataContainer leader_data_;    
  FrankaDataContainer follower_data_;  

  Vector7d q_target_;  
  Vector7d q_target_last_;   
  Vector7d dq_unsaturated_;  
  Vector7d dq_target_;       
  Vector7d dq_target_last_;  

  Vector7d dq_max_lower_;              
  Vector7d dq_max_upper_;              
  Vector7d ddq_max_lower_;             
  Vector7d ddq_max_upper_;             
  double velocity_ramp_shift_{0.25};   
  double velocity_ramp_increase_{20};  

  Vector7d k_p_follower_;  
  Vector7d k_d_follower_;  
  Vector7d k_d_leader_;    
  Vector7d k_dq_;          

  double force_feedback_idle_{0.5};      
  double force_feedback_guiding_{0.95};  

  double decrease_factor_{0.95};  

  bool initArm(hardware_interface::RobotHW* robot_hw,
               FrankaDataContainer& arm_data,
               const std::string& arm_id,
               const std::vector<std::string>& joint_names);

  void updateArm(FrankaDataContainer& arm_data);

  Vector7d saturateAndLimit(const Vector7d& x_calc,
                            const Vector7d& x_last,
                            const Vector7d& x_max,
                            const Vector7d& dx_max,
                            const double& delta_t);

  double rampParameter(const double& x,
                       const double& neg_x_asymptote,
                       const double& pos_x_asymptote,
                       const double& shift_along_x,
                       const double& increase_factor);

  bool debug_;
  std::mutex dynamic_reconfigure_mutex_;
  double leader_damping_scaling_{1.0};
  double follower_stiffness_scaling_{1.0};

  ros::NodeHandle dynamic_reconfigure_teleop_param_node_;
  std::unique_ptr<dynamic_reconfigure::Server<franka_example_controllers::teleop_paramConfig>>
      dynamic_server_teleop_param_;
  void teleopParamCallback(franka_example_controllers::teleop_paramConfig& config, uint32_t level);

  franka_hw::TriggerRate publish_rate_{60.0};
  realtime_tools::RealtimePublisher<sensor_msgs::JointState> leader_target_pub_;
  realtime_tools::RealtimePublisher<sensor_msgs::JointState> follower_target_pub_;
  realtime_tools::RealtimePublisher<std_msgs::Float64> leader_contact_pub_;
  realtime_tools::RealtimePublisher<std_msgs::Float64> follower_contact_pub_;

  void publishLeaderTarget();
  void publishFollowerTarget();
  void publishLeaderContact();
  void publishFollowerContact();
};
}  
