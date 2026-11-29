cmake_minimum_required(VERSION 3.8)
project(rt1_physics_policy)

find_package(ament_cmake REQUIRED)
find_package(ament_cmake_python REQUIRED)

# Python modules (training, export, guardrail) -> importable as rt1_physics_policy.*
ament_python_install_package(${PROJECT_NAME})

# ROS node: '#!/usr/bin/env python3' resolves to /opt/venv (torch, onnxruntime)
install(PROGRAMS scripts/live_inference_node.py DESTINATION lib/${PROJECT_NAME})
install(DIRECTORY launch DESTINATION share/${PROJECT_NAME})

ament_package()