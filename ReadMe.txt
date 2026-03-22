ReadMe
================

This file provides:
(a) Dataset URL/Source
(b) Software and Hardware requirements
(c) Detailed instructions to execute the source code

------------------------------------------------------------
A) Dataset URL / Source
------------------------------------------------------------

1) Inference/Test Rosbag Dataset (dynamic warehouse)
Source URL:
https://drive.google.com/file/d/1XX4M-aB5aFtj7gPMJKVAeRICdEEAT-EG/view?usp=sharing

Suggested local path after extraction:
~/Downloads/dynamic_warehouse.bag

2) Trained Model Weights
Source URL:
https://drive.google.com/file/d/10ZwHyT7Ql1DYofe4p1jCEAj4rEfg499J/view?usp=sharing

Suggested local path:
~/catkin_ws_3/src/mms_slam/config/trained_model.pth

3) Training Dataset Sources (if training is required)
- COCO train2017:
  http://images.cocodataset.org/zips/train2017.zip
- COCO val2017:
  http://images.cocodataset.org/zips/val2017.zip
- AGV labeled data:
  https://drive.google.com/file/d/1iiPo3WzHleqn-vBoo7GctPQ1ndyUIj5_/view?usp=sharing

------------------------------------------------------------
B) Software and Hardware Requirements
------------------------------------------------------------

Operating System:
- Ubuntu 20.04 (64-bit)

ROS:
- ROS Noetic

Core Libraries:
- Ceres Solver
- PCL (tested around 1.8.x)
- OctoMap
- OpenCV

Python/ML Runtime:
- Conda environment (recommended)
- PyTorch + torchvision compatible with your CUDA version
- MMDetection (local dependency under dependency/mmdet)
- Python packages used by segmentation node: rospkg, pycocotools, addict, alfred-py (if missing)

ROS Packages (recommended for visualization/bridges):
- ros-noetic-hector-trajectory-server
- ros-noetic-foxglove-bridge
- ros-noetic-foxglove-msgs
- ros-noetic-rosbridge-server

Hardware:
Minimum:
- 4-core CPU
- 16 GB RAM
- NVIDIA GPU with CUDA support (4 GB VRAM class works with skip-frame settings)

Recommended:
- NVIDIA RTX 3050 (4 GB VRAM) or better
- 6+ core CPU
- 32 GB RAM
- Intel RealSense L515 (optional, if running with live sensor instead of rosbag)

------------------------------------------------------------
C) Detailed Instructions to Execute the Source Code
------------------------------------------------------------

1) Build ROS workspace

cd ~/catkin_ws_3/src
git clone https://github.com/wh200720041/mms_slam.git
cd ~/catkin_ws_3
catkin_make
source devel/setup.bash

2) Make Python nodes executable

cd ~/catkin_ws_3/src/mms_slam/src
chmod +x pointbert_node.py

3) Create/activate conda environment (example)

conda create -n solo python=3.7 -y
conda activate solo

4) Install PyTorch and required Python packages
(Choose versions matching your CUDA stack)

conda install pytorch torchvision torchaudio cudatoolkit -c pytorch -y
conda install -c conda-forge addict rospkg pycocotools -y
pip install alfred-py

5) Install local MMDetection dependency

cd ~/catkin_ws_3/src/mms_slam/dependency/mmdet
python setup.py install

6) Place model file

cp ~/Downloads/trained_model.pth ~/catkin_ws_3/src/mms_slam/config/

7) Prepare rosbag (if not using live camera)

cd ~/Downloads
unzip dynamic_warehouse.zip

8) Run one of the pipelines

A. Full mapping pipeline:
roslaunch mms_slam mms_slam_mapping.launch

B. Localization pipeline:
roslaunch mms_slam mms_slam.launch

C. Detection-only pipeline:
roslaunch mms_slam mms_slam_detection.launch

D. Foxglove-based launch (recommended UI):
roslaunch mms_slam mms_slam_foxglove.launch

9) Optional live sensor setup (Intel RealSense L515)
- Install librealsense and realsense-ros
- Enable RealSense node in launch file and disable rosbag playback

10) Verify runtime topics quickly

rostopic list
rostopic hz /filtered_points_static
rostopic hz /pointbert_node/semantic_label

11) Training (optional)

cd ~/catkin_ws_3/src/mms_slam/train
python train.py train_param.py

Notes:
- If GPU memory is limited, increase skip_frame in launch/params.
- If loop closures are too sparse, adjust similarity/temporal thresholds.
- If module import errors occur, confirm conda environment is active before roslaunch.
