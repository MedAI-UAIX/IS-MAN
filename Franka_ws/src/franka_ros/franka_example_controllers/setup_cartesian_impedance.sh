#!/bin/bash




FRANKA_EXAMPLE_CONTROLLERS_PATH=~/ws_moveit/src/franka_ros/franka_example_controllers
PANDA_MOVEIT_CONFIG_PATH=~/ws_moveit/src/franka_ros/panda_moveit_config


if [ ! -d "$FRANKA_EXAMPLE_CONTROLLERS_PATH" ]; then
    echo "Error: franka_example_controllers package not found in $FRANKA_EXAMPLE_CONTROLLERS_PATH."
    exit 1
fi


echo "Replacing configuration and source files for Cartesian Impedance Control..."
cp ./config/franka_example_controllers.yaml "$FRANKA_EXAMPLE_CONTROLLERS_PATH/config/"
cp ./cfg/compliance_param.cfg "$FRANKA_EXAMPLE_CONTROLLERS_PATH/cfg/"
cp ./include/pseudo_inversion.h "$FRANKA_EXAMPLE_CONTROLLERS_PATH/include/"
cp ./src/cartesian_impedance_example_controller.cpp "$FRANKA_EXAMPLE_CONTROLLERS_PATH/src/"


if [ ! -d "$PANDA_MOVEIT_CONFIG_PATH" ]; then
    echo "Adding panda_moveit_config package..."
    cp -r ./panda_moveit_config "$FRANKA_EXAMPLE_CONTROLLERS_PATH/../"
else
    echo "panda_moveit_config package already exists."
fi


echo "Compiling the workspace..."
cd ~/ws_moveit
catkin_make || { echo "Error: catkin_make failed."; exit 1; }


echo "Sourcing the workspace..."
source devel/setup.bash


LAUNCH_FILE_PATH="$FRANKA_EXAMPLE_CONTROLLERS_PATH/launch/franka_moveit.launch"
if [ ! -f "$LAUNCH_FILE_PATH" ]; then
    echo "Adding franka_moveit.launch file..."
    cp ./launch/franka_moveit.launch "$FRANKA_EXAMPLE_CONTROLLERS_PATH/launch/"
else
    echo "franka_moveit.launch already exists."
fi

echo "Setup complete. Run the controller with:"
echo "roslaunch franka_example_controllers franka_moveit.launch"
