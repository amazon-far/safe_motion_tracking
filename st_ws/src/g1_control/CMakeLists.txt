cmake_minimum_required(VERSION 3.8)
project(g1_control)

if(NOT CMAKE_CXX_STANDARD)
  set(CMAKE_CXX_STANDARD 17)
endif()

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

# Find dependencies
find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(unitree_hg REQUIRED)
find_package(std_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(diagnostic_msgs REQUIRED)
find_package(g1_control_msgs REQUIRED)
find_package(Eigen3 REQUIRED)

if(NOT ONNXRUNTIME_ROOT AND DEFINED ENV{ONNXRUNTIME_ROOT})
  set(ONNXRUNTIME_ROOT "$ENV{ONNXRUNTIME_ROOT}")
endif()
find_path(ONNXRUNTIME_INCLUDE_DIR onnxruntime_cxx_api.h
  PATHS "${ONNXRUNTIME_ROOT}/include"
  NO_DEFAULT_PATH
  REQUIRED
)
find_library(ONNXRUNTIME_LIBRARY onnxruntime
  PATHS "${ONNXRUNTIME_ROOT}/lib"
  NO_DEFAULT_PATH
  REQUIRED
)
get_filename_component(ONNXRUNTIME_LIBRARY_DIR
  "${ONNXRUNTIME_LIBRARY}"
  DIRECTORY
)

# MuJoCo configuration
if(NOT MUJOCO_DIR AND DEFINED ENV{MUJOCO_DIR})
  set(MUJOCO_DIR "$ENV{MUJOCO_DIR}")
endif()
if(NOT MUJOCO_DIR)
  set(MUJOCO_DIR "/opt/mujoco")
endif()
set(MUJOCO_DIR "${MUJOCO_DIR}" CACHE PATH "MuJoCo installation directory")
find_path(MUJOCO_INCLUDE_DIR mujoco/mujoco.h
  PATHS "${MUJOCO_DIR}/include"
  NO_DEFAULT_PATH
  REQUIRED
)
find_library(MUJOCO_LIBRARY mujoco
  PATHS "${MUJOCO_DIR}/lib"
  NO_DEFAULT_PATH
  REQUIRED
)
get_filename_component(MUJOCO_LIBRARY_DIR "${MUJOCO_LIBRARY}" DIRECTORY)

# The G1 model shared with training (st_rl/assets/unitree_g1)
get_filename_component(MODEL_DIR
  "${CMAKE_CURRENT_SOURCE_DIR}/../../../st_rl/assets/unitree_g1"
  REALPATH
)
set(MODEL_PATH "${MODEL_DIR}/scene_flat.xml")
if(NOT EXISTS "${MODEL_PATH}")
  message(FATAL_ERROR "G1 model not found at ${MODEL_PATH}")
endif()

# C++ Executables

set(UNITREE_EXAMPLE_SRC ${CMAKE_CURRENT_SOURCE_DIR}/../third_party/unitree_ros2/example/src)
add_executable(hardware_interface_node
  src/hardware_interface_node.cpp
  ${UNITREE_EXAMPLE_SRC}/src/common/motor_crc_hg.cpp
)
target_include_directories(hardware_interface_node PRIVATE
  ${UNITREE_EXAMPLE_SRC}/include
  ${UNITREE_EXAMPLE_SRC}/include/common
)
add_executable(onnx_policy_node src/onnx_policy_node.cpp)
add_executable(state_machine_node src/state_machine_node.cpp)
target_compile_definitions(
  state_machine_node PRIVATE DEFAULT_MODEL_PATH="${MODEL_PATH}"
)

# Target dependencies and linking
ament_target_dependencies(hardware_interface_node rclcpp unitree_hg g1_control_msgs diagnostic_msgs std_msgs)
target_link_libraries(hardware_interface_node Eigen3::Eigen)

target_include_directories(onnx_policy_node PRIVATE
  ${ONNXRUNTIME_INCLUDE_DIR}
  ${MUJOCO_INCLUDE_DIR}
)
ament_target_dependencies(onnx_policy_node rclcpp std_msgs g1_control_msgs)
target_link_libraries(onnx_policy_node
  ${ONNXRUNTIME_LIBRARY}
  ${MUJOCO_LIBRARY}
  Eigen3::Eigen
)

target_include_directories(state_machine_node PRIVATE ${MUJOCO_INCLUDE_DIR})
ament_target_dependencies(state_machine_node
  rclcpp
  unitree_hg
  std_msgs
  diagnostic_msgs
  g1_control_msgs
)
target_link_libraries(state_machine_node ${MUJOCO_LIBRARY})

add_executable(mocap_node src/mocap_node.cpp)
ament_target_dependencies(mocap_node rclcpp geometry_msgs g1_control_msgs)

add_executable(state_visualizer_node src/state_visualizer_node.cpp)
ament_target_dependencies(state_visualizer_node rclcpp std_msgs)

find_package(OpenGL REQUIRED)
find_package(glfw3 QUIET)
add_executable(sim_node src/sim_node.cpp)
target_compile_definitions(sim_node PRIVATE DEFAULT_MODEL_PATH="${MODEL_PATH}")
target_include_directories(sim_node PRIVATE ${MUJOCO_INCLUDE_DIR})
ament_target_dependencies(sim_node
  geometry_msgs
  rclcpp
  unitree_hg
  std_msgs
  g1_control_msgs
)
target_link_libraries(sim_node ${MUJOCO_LIBRARY} ${OPENGL_LIBRARIES} glfw)
set_target_properties(sim_node PROPERTIES
  INSTALL_RPATH "${MUJOCO_LIBRARY_DIR}"
  BUILD_WITH_INSTALL_RPATH TRUE
)

# Install C++ targets
install(TARGETS
  hardware_interface_node
  mocap_node
  onnx_policy_node
  sim_node
  state_machine_node
  state_visualizer_node
  DESTINATION lib/${PROJECT_NAME})

# Add RPATHs from the resolved libraries so reconfiguration does not depend on
# ONNXRUNTIME_ROOT still being present in the shell environment.
set_target_properties(state_machine_node PROPERTIES
  INSTALL_RPATH "${MUJOCO_LIBRARY_DIR}"
  BUILD_WITH_INSTALL_RPATH TRUE
)
set_target_properties(onnx_policy_node PROPERTIES
  INSTALL_RPATH "${MUJOCO_LIBRARY_DIR};${ONNXRUNTIME_LIBRARY_DIR}"
  BUILD_WITH_INSTALL_RPATH TRUE
)

install(DIRECTORY launch/
  DESTINATION share/${PROJECT_NAME}
  FILES_MATCHING PATTERN "*.launch.py"
)

install(PROGRAMS
  scripts/hardware_debugging_node.py
  DESTINATION lib/${PROJECT_NAME}
)

install(DIRECTORY "${MODEL_DIR}/"
  DESTINATION share/${PROJECT_NAME}/assets/unitree_g1
)

ament_package()
