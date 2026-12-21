# 🤖 Franka ROS Workspace for Robotic Control

## 📍 Overview

This directory contains the ROS workspace designed for developing and running control applications for the [Franka Emika Panda](https://franka.de/) robot within the IS-MAN system.

It integrates the official Franka ROS packages (franka_ros) along with custom controllers and configuration files, providing a clean and robust environment for real-time robot control, motion execution, and controller development essential for autonomous ultrasound scanning.

---

## Repository Structure

```
Franka_ws/
├── src/
│   ├── franka/                  # 🦾 Franka core libraries
│   ├── franka_ros/              # 🔗 Official Franka ROS packages
│   ├── robotiq_ft_sensor/       # 📊 Force-Torque sensor driver
│   └── franka.rviz              # 🖥️ RViz visualization config
└── README.md
```

---

### Key Features

- **Integrated Franka ROS Stack**
  Includes franka_ros, moveit_franka, and related dependencies for streamlined setup.

- **Real-Time Controller Management**
  Supports dynamic loading and switching of multiple controllers required for compliant ultrasound scanning.

- **Perception-Action Loop**
  Receives anatomical keypoints and lesion targets from upstream AI modules to dynamically adjust scanning trajectories.

- **Native Safety Constraints**
  Integrates libfranka safety controllers for real-time collision detection, joint limits, and Cartesian force/torque monitoring.

- **Modular ROS Interfaces**
  Provides standardized ROS topics/services for easy integration with autonomous state machines and path planners.

---

## 🛠️ Installation & Environment Setup

Follow these steps to set up the Franka ROS workspace.

### 📌 Dependencies

The version requirements listed below are recommended configurations. Our code may be compatible with other mainstream versions of these dependencies, but full compatibility testing has not been completed.

- [Ubuntu 20.04](https://releases.ubuntu.com/20.04/)
- [ROS Noetic](https://wiki.ros.org/noetic)
- [MoveIt](https://moveit.ai/)
- [Franka ROS Interface](https://github.com/frankarobotics/franka_ros)
- Python ≥3.7
- [libfranka ≥0.13.0](https://github.com/frankarobotics/libfranka)
- [OpenCV](https://opencv.org/)
- [FishBot ROS Installation Tool](https://github.com/fishros/install) (recommended for simplified ROS setup)

---

### 1. Clone the repository

```bash
git clone https://github.com/MedAI-UAIX/IS-MAN.git
cd IS-MAN/Franka_ws
```

### 2. Build the workspace

```bash
catkin_make -DPYTHON_EXECUTABLE=/usr/bin/python3
```

### 3. Source ROS workspace

```bash
source devel/setup.bash
```

### 4. Start ROS Master

Open the first terminal and start the ROS core:

```bash
roscore
```

### 5. Launch the Cartesian pose topic controller

Open a second terminal. Set `ROBOT_IP` to the IP address of your Franka robot before launching the controller.

```bash
source devel/setup.bash
roslaunch franka_example_controllers cartesian_pose_controller_topic.launch robot_ip:=172.16.0.3
```
Replace 172.16.0.3 with the actual IP address of your Franka robot.