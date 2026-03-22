#!/usr/bin/env python
import os
import sys
import threading
import numpy as np
import cv2
import matplotlib.pyplot as plt
import pdb
import rospy
from sensor_msgs.msg import Image
from mmdet.apis import init_detector, inference_detector, show_result_ins, show_result
import time
from datetime import datetime
import torch
from collections import deque
import json
import pickle

# Local path to trained weights file
ROOT_PATH = os.path.join(os.environ['HOME'], 'catkin_ws/src/mms_slam/')
MODEL_PATH = 'config/trained_model.pth'
CONFIG_PATH = 'config/training_param.py'
ROS_HOME = os.environ.get('ROS_HOME', os.path.join(os.environ['HOME'], ROOT_PATH))
RGB_TOPIC = '/camera/color/image_raw'
# COCO Class names
# Index of the class in the list is its ID. For example, to get ID of
# the teddy bear class, use: CLASS_NAMES.index('teddy bear')
CLASS_NAMES = ['BG', 'person', 'agv']


class PointBertNode(object):
    def __init__(self):
        self.skip_frame = rospy.get_param('~skip_frame', 0)
        self.counter = self.skip_frame
        rospy.loginfo('skip %d frame' % self.skip_frame)
        
        # Temporal buffer for smoothing (3 frames)
        self.mask_buffer = deque(maxlen=3)
        self.use_temporal_smoothing = rospy.get_param('~temporal_smoothing', True)
        
        # Segmentation result saving
        self.save_segmentation = rospy.get_param('~save_segmentation', False)
        self.save_path = rospy.get_param('~segmentation_save_path', 
                                         os.path.join(os.environ['HOME'], 'segmentation_results'))
        self.save_format = rospy.get_param('~save_format', 'all')  # 'masks', 'json', 'all'
        self.frame_counter = 0
        
        if self.save_segmentation:
            os.makedirs(self.save_path, exist_ok=True)
            os.makedirs(os.path.join(self.save_path, 'masks'), exist_ok=True)
            os.makedirs(os.path.join(self.save_path, 'visualizations'), exist_ok=True)
            os.makedirs(os.path.join(self.save_path, 'annotations'), exist_ok=True)
            rospy.loginfo(f'Saving segmentation results to: {self.save_path}')
        # Get root path and model path
        root_path = rospy.get_param('~root_path', ROOT_PATH)
        model_path = rospy.get_param('~model_path', MODEL_PATH)
        checkpoint_file = os.path.join(root_path, model_path)

        config_path = rospy.get_param('~config_path', CONFIG_PATH)
        config_file = os.path.join(root_path, config_path)

        # Get input RGB topic.
        self._rgb_input_topic = rospy.get_param('~input', RGB_TOPIC)

        self._visualization = rospy.get_param('~visualization', True)

        self._score_thr = 0.30

        # Create model object in inference mode with memory optimization
        self._model = init_detector(config_file, checkpoint_file, device='cuda:0')
        
        # Enable GPU memory optimization for RTX 3050 (4GB VRAM)
        torch.cuda.empty_cache()
        if torch.cuda.is_available():
            # Set memory growth to avoid OOM
            torch.backends.cudnn.benchmark = True
            rospy.loginfo('GPU Memory Optimization enabled for CUDA device')
        
        # Mixed precision disabled by default (model compatibility)
        self._use_mixed_precision = rospy.get_param('~use_mixed_precision', False)
        if self._use_mixed_precision:
            rospy.logwarn('Mixed precision (FP16) enabled - ensure model supports it')
        else:
            rospy.loginfo('Using FP32 precision for model compatibility')

        self._class_names = rospy.get_param('~class_names', CLASS_NAMES)

        self._last_msg = None
        self._msg_lock = threading.Lock()

        # self._class_colors = visualize.random_colors(len(CLASS_NAMES))

        self._publish_rate = rospy.get_param('~publish_rate', 100)

    def imgmsg_to_cv2(self, img_msg):
        if img_msg.encoding != "rgb8":
            rospy.logwarn_once("This Coral detect node has been hardcoded to the 'bgr8' encoding.  Come change the code if you're actually trying to implement a new camera")
        dtype = np.dtype("uint8") # Hardcode to 8 bits...
        dtype = dtype.newbyteorder('>' if img_msg.is_bigendian else '<')
        image_opencv = np.ndarray(shape=(img_msg.height, img_msg.width, 3), # and three channels of data. Since OpenCV works with bgr natively, we don't need to reorder the channels.
                        dtype=dtype, buffer=img_msg.data)
        # If the byt order is different between the message and the system.
        if img_msg.is_bigendian == (sys.byteorder == 'little'):
            image_opencv = image_opencv.byteswap().newbyteorder()
        image_reverse = np.flip(image_opencv, axis=2)

        return image_reverse

    def cv2_to_imgmsg(self, cv_image):
        img_msg = Image()
        img_msg.height = cv_image.shape[0]
        img_msg.width = cv_image.shape[1]
        img_msg.encoding = "bgr8"
        img_msg.is_bigendian = 0
        img_msg.data = cv_image.tobytes()
        img_msg.step = len(img_msg.data) // img_msg.height # That double line is actually integer division, not a comment
        return img_msg
    
    def temporal_smooth_mask(self, mask):
        """Apply temporal smoothing using median filter across frames"""
        if not self.use_temporal_smoothing:
            return mask
        
        self.mask_buffer.append(mask)
        
        if len(self.mask_buffer) < 2:
            return mask
        
        # Majority voting / median across temporal window
        stacked = np.array(list(self.mask_buffer))
        smoothed = np.median(stacked, axis=0).astype(np.uint8)
        return smoothed
    
    def overlay_class_statistics(self, image, class_ids, scores):
        """Overlay detection statistics on image"""
        if len(class_ids) == 0:
            return image
        
        # Count instances per class
        class_counts = {}
        for cls_id in class_ids:
            if cls_id < len(self._class_names):
                class_name = self._class_names[cls_id]
                class_counts[class_name] = class_counts.get(class_name, 0) + 1
        
        # Draw semi-transparent background panel
        overlay = image.copy()
        panel_height = 30 * len(class_counts) + 50
        cv2.rectangle(overlay, (10, 10), (320, panel_height), (0, 0, 0), -1)
        alpha = 0.6
        cv2.addWeighted(overlay, alpha, image, 1 - alpha, 0, image)
        
        # Draw title
        y_offset = 35
        cv2.putText(image, "Detected Objects:", (20, y_offset),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        # Draw class counts with color coding
        y_offset += 30
        colors = [(0, 0, 255), (0, 255, 0), (255, 0, 0)]  # BGR format
        for idx, (class_name, count) in enumerate(sorted(class_counts.items())):
            text = f"{class_name}: {count}"
            color = colors[idx % len(colors)]
            cv2.putText(image, text, (30, y_offset),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            y_offset += 28
        
        return image
    
    def run_inference_with_memory_optimization(self, image):
        """Run inference with GPU memory optimization for 4GB VRAM"""
        # Clear cache before inference
        torch.cuda.empty_cache()
        
        try:
            # Only use mixed precision if explicitly enabled and model supports it
            if self._use_mixed_precision:
                with torch.cuda.amp.autocast():
                    result = inference_detector(self._model, image)
            else:
                # Standard FP32 inference (compatible with most models)
                result = inference_detector(self._model, image)
            
            # Move results to CPU immediately to free GPU memory
            if isinstance(result, tuple):
                result = tuple(r.cpu() if torch.is_tensor(r) else r for r in result)
            elif hasattr(result, 'cpu'):
                result = result.cpu()
            
        except RuntimeError as e:
            error_msg = str(e)
            if 'out of memory' in error_msg.lower():
                rospy.logerr(f"GPU OOM: {error_msg[:100]}. Clearing cache...")
                torch.cuda.empty_cache()
                # Retry with standard precision
                try:
                    result = inference_detector(self._model, image)
                except Exception as retry_error:
                    rospy.logerr(f"Retry failed: {retry_error}. Skipping frame.")
                    return None
            else:
                rospy.logerr(f"Inference error: {error_msg[:150]}")
                return None
        
        # Clear cache after inference
        torch.cuda.empty_cache()
        
        return result
    
    def extract_segmentation_results(self, result, image, frame_id):
        """Extract detailed segmentation information for analysis"""
        if not result or result == [None]:
            return None
        
        cur_result = result[0]
        seg_masks = cur_result[0].cpu().numpy().astype(np.uint8)  # [N, H, W]
        class_ids = cur_result[1].cpu().numpy()  # [N]
        scores = cur_result[2].cpu().numpy()  # [N]
        
        # Filter by score threshold
        vis_inds = scores > self._score_thr
        seg_masks = seg_masks[vis_inds]
        class_ids = class_ids[vis_inds]
        scores = scores[vis_inds]
        
        # Build segmentation data structure
        seg_data = {
            'frame_id': frame_id,
            'timestamp': time.time(),
            'image_shape': image.shape,
            'num_instances': len(class_ids),
            'instances': []
        }
        
        for i in range(len(class_ids)):
            class_id = int(class_ids[i])
            class_name = self._class_names[class_id] if class_id < len(self._class_names) else f'class_{class_id}'
            
            # Calculate instance properties
            mask = seg_masks[i]
            area = np.sum(mask > 0)
            
            # Get bounding box
            ys, xs = np.where(mask > 0)
            if len(xs) > 0 and len(ys) > 0:
                bbox = [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]
                centroid = [float(xs.mean()), float(ys.mean())]
            else:
                bbox = [0, 0, 0, 0]
                centroid = [0.0, 0.0]
            
            instance_data = {
                'instance_id': i,
                'class_id': class_id,
                'class_name': class_name,
                'score': float(scores[i]),
                'area': int(area),
                'bbox': bbox,  # [x_min, y_min, x_max, y_max]
                'centroid': centroid,  # [x, y]
                'mask_shape': mask.shape
            }
            
            seg_data['instances'].append(instance_data)
        
        return seg_data, seg_masks, class_ids, scores
    
    def save_segmentation_data(self, seg_data, seg_masks, class_ids, image, frame_id):
        """Save segmentation results to disk in multiple formats"""
        if not self.save_segmentation:
            return
        
        # Save JSON annotation
        if self.save_format in ['json', 'all']:
            json_path = os.path.join(self.save_path, 'annotations', f'frame_{frame_id:06d}.json')
            with open(json_path, 'w') as f:
                json.dump(seg_data, f, indent=2)
        
        # Save individual masks
        if self.save_format in ['masks', 'all']:
            for i, mask in enumerate(seg_masks):
                mask_path = os.path.join(self.save_path, 'masks', 
                                        f'frame_{frame_id:06d}_inst_{i:02d}.png')
                cv2.imwrite(mask_path, mask * 255)
        
        # Save colored visualization
        if self.save_format in ['all']:
            vis_image = self.create_segmentation_visualization(image, seg_masks, class_ids, seg_data)
            vis_path = os.path.join(self.save_path, 'visualizations', f'frame_{frame_id:06d}.png')
            cv2.imwrite(vis_path, cv2.cvtColor(vis_image, cv2.COLOR_RGB2BGR))
        
        # Print statistics every 50 frames
        if frame_id % 50 == 0:
            rospy.loginfo(f"Saved segmentation for frame {frame_id}: {seg_data['num_instances']} instances")
    
    def create_segmentation_visualization(self, image, seg_masks, class_ids, seg_data):
        """Create a colored segmentation visualization with labels"""
        vis_image = image.copy()
        
        # Color map for different classes
        colors = [
            (255, 0, 0),    # Red - Person
            (0, 255, 0),    # Green - AGV
            (0, 0, 255),    # Blue - Shelf
            (255, 255, 0),  # Yellow - Box
            (255, 0, 255),  # Magenta - Forklift
        ]
        
        # Draw each instance
        for i, (mask, class_id) in enumerate(zip(seg_masks, class_ids)):
            color = colors[class_id % len(colors)]
            
            # Create colored mask overlay
            colored_mask = np.zeros_like(vis_image)
            colored_mask[mask > 0] = color
            
            # Blend with original image
            vis_image = cv2.addWeighted(vis_image, 1.0, colored_mask, 0.4, 0)
            
            # Draw contours
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(vis_image, contours, -1, color, 2)
            
            # Add label
            instance = seg_data['instances'][i]
            label_text = f"{instance['class_name']}: {instance['score']:.2f}"
            centroid = instance['centroid']
            cv2.putText(vis_image, label_text, 
                       (int(centroid[0]), int(centroid[1])),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
        
        return vis_image

    def run(self):
        self._mask_pub = rospy.Publisher('~mask', Image, queue_size=1)
        self._semantic_pub = rospy.Publisher('~semantic_label', Image, queue_size=1)
        vis_pub = rospy.Publisher('~visualization', Image, queue_size=1)

        rospy.Subscriber(self._rgb_input_topic, Image,
                         self._image_callback, queue_size=1)

        rate = rospy.Rate(self._publish_rate)
        while not rospy.is_shutdown():
            if self._msg_lock.acquire(False):
                msg = self._last_msg
                self._last_msg = None
                self._msg_lock.release()
            else:
                rate.sleep()
                continue

            if msg is not None:
                np_image = self.imgmsg_to_cv2(msg)
                start_time = time.time()
                
                # Use GPU-optimized inference
                result = self.run_inference_with_memory_optimization(np_image)
                
                detect_time = time.time() - start_time
                
                # Handle failed inference
                if result is None:
                    rospy.logwarn_throttle(5, 'Inference failed, skipping frame')
                    rate.sleep()
                    continue
                
                rospy.loginfo_throttle(10, 'Segmentation time: %.3f s' % detect_time)
                
                # Extract and save segmentation results if enabled
                if self.save_segmentation and result is not None:
                    seg_data = self.extract_segmentation_results(result, np_image, self.frame_counter)
                    if seg_data is not None:
                        seg_info, seg_masks, class_ids, scores = seg_data
                        self.save_segmentation_data(seg_info, seg_masks, class_ids, np_image, self.frame_counter)
                    self.frame_counter += 1
                
                result_msg, semantic_msg = self._build_result_and_semantic_msg(msg, result)
                self._mask_pub.publish(result_msg)
                self._semantic_pub.publish(semantic_msg)

                # Visualize results with enhanced statistics
                if self._visualization:  
                    if not result or result == [None]:
                        vis_pub.publish(msg)
                    else:
                        cv_result = show_result_ins(np_image, result, self._model.CLASSES, self._score_thr)
                        
                        # Add class statistics overlay
                        cur_result = result[0]
                        if cur_result is not None and len(cur_result) >= 3:
                            cate_label = cur_result[1].cpu().numpy()
                            score = cur_result[2].cpu().numpy()
                            vis_inds = score > self._score_thr
                            filtered_labels = cate_label[vis_inds]
                            filtered_scores = score[vis_inds]
                            
                            cv_result = self.overlay_class_statistics(cv_result, filtered_labels, filtered_scores)
                        
                        image_msg = self.cv2_to_imgmsg(cv_result)
                        vis_pub.publish(image_msg)
            rate.sleep()

    def _build_result_and_semantic_msg(self, msg, result):
        result_msg = Image()
        semantic_msg = Image()
        result_msg.header = msg.header
        semantic_msg.header = msg.header
        result_msg.encoding = "mono8"
        semantic_msg.encoding = "mono8"
        if not result or result == [None]:
            result_msg.height = 720
            result_msg.width = 1280
            result_msg.step = result_msg.width
            result_msg.is_bigendian = False
            mask_sum = np.zeros(shape=(1280,720),dtype=np.uint8)
            result_msg.data = mask_sum.tobytes()
            semantic_msg.height = 720
            semantic_msg.width = 1280
            semantic_msg.step = semantic_msg.width
            semantic_msg.is_bigendian = False
            semantic_label_img = np.zeros(shape=(1280,720),dtype=np.uint8)
            semantic_msg.data = semantic_label_img.tobytes()
            return result_msg, semantic_msg
        cur_result = result[0]
        seg_label = cur_result[0]
        seg_label = seg_label.cpu().numpy().astype(np.uint8)
        cate_label = cur_result[1]
        cate_label = cate_label.cpu().numpy()
        score = cur_result[2].cpu().numpy()

        vis_inds = score > self._score_thr
        seg_label = seg_label[vis_inds]
        result_msg.height = seg_label.shape[1]
        result_msg.width = seg_label.shape[2]
        result_msg.step = result_msg.width
        result_msg.is_bigendian = False
        semantic_msg.height = seg_label.shape[1]
        semantic_msg.width = seg_label.shape[2]
        semantic_msg.step = semantic_msg.width
        semantic_msg.is_bigendian = False
        num_mask = seg_label.shape[0]
        cate_label = cate_label[vis_inds]
        cate_score = score[vis_inds]

        mask_sum = np.zeros(shape=(result_msg.height,result_msg.width),dtype=np.uint8)
        semantic_label_img = np.zeros(shape=(result_msg.height,result_msg.width),dtype=np.uint8)
        for i in range(num_mask):
            class_id = cate_label[i] # 0,1,2
            mask_sum += seg_label[i, :, :] * (class_id+1)
            semantic_label_img += seg_label[i, :, :] * class_id
        
        # Apply temporal smoothing to reduce flicker
        mask_sum = self.temporal_smooth_mask(mask_sum)
        semantic_label_img = self.temporal_smooth_mask(semantic_label_img)
        
        result_msg.data = mask_sum.tobytes()
        semantic_msg.data = semantic_label_img.tobytes()
        return result_msg, semantic_msg



    def _image_callback(self, msg):
        # rospy.logwarn("Get an image")
        self.counter -= 1
        if self.counter >= 0:
            return
        self.counter = self.skip_frame 
        if self._msg_lock.acquire(False):
            self._last_msg = msg
            self._msg_lock.release()


def main():
    rospy.init_node('pointbert_node')

    node = PointBertNode()
    node.run()


if __name__ == '__main__':
    main()
