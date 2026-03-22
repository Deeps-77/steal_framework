#ifndef DYNAMIC_OBJECT_FILTER_H
#define DYNAMIC_OBJECT_FILTER_H

#include <pcl/point_cloud.h>
#include <pcl/point_types.h>
#include <Eigen/Dense>
#include <map>
#include <deque>
#include <ros/ros.h>

// Filter for detecting and removing dynamic objects from point clouds
class DynamicObjectFilter {
public:
    struct ObjectTrack {
        int semantic_class;
        Eigen::Vector3d position;
        Eigen::Vector3d velocity;
        int age;
        bool is_static;
    };
    
    DynamicObjectFilter(double movement_threshold = 0.15, int history_size = 10)
        : movement_threshold_(movement_threshold), history_size_(history_size) {
        ROS_INFO("DynamicObjectFilter initialized: threshold=%.2f, history=%d", 
                 movement_threshold, history_size);
    }
    
    // Filter dynamic objects from point cloud
    void filterDynamicObjects(
        pcl::PointCloud<pcl::PointXYZRGB>::Ptr& cloud,
        const std::vector<int>& semantic_labels) {
        
        if (cloud->empty() || semantic_labels.empty()) return;
        
        int removed_count = 0;
        
        for (size_t i = 0; i < cloud->points.size() && i < semantic_labels.size(); i++) {
            int label = semantic_labels[i];
            
            // Classes likely to be dynamic: 1=person, 2=agv (moving)
            if (label == 1 || (label == 2 && isDynamicAGV(cloud->points[i]))) {
                Eigen::Vector3d pos(cloud->points[i].x, 
                                   cloud->points[i].y, 
                                   cloud->points[i].z);
                
                if (isMoving(pos, label)) {
                    // Mark point as invalid (NaN) to remove from SLAM
                    cloud->points[i].x = std::numeric_limits<float>::quiet_NaN();
                    cloud->points[i].y = std::numeric_limits<float>::quiet_NaN();
                    cloud->points[i].z = std::numeric_limits<float>::quiet_NaN();
                    removed_count++;
                }
            }
        }
        
        ROS_INFO_THROTTLE(5, "Filtered %d dynamic points", removed_count);
    }
    
    void reset() {
        position_history_.clear();
    }
    
private:
    double movement_threshold_;  // Variance threshold for movement detection
    int history_size_;
    std::map<int, std::deque<Eigen::Vector3d>> position_history_;
    
    bool isDynamicAGV(const pcl::PointXYZRGB& point) {
        // AGVs near ground level and within certain range
        return point.z < 0.5 && point.z > -0.2;
    }
    
    bool isMoving(const Eigen::Vector3d& pos, int class_id) {
        auto& history = position_history_[class_id];
        history.push_back(pos);
        
        // Maintain history size
        if (history.size() > static_cast<size_t>(history_size_)) {
            history.pop_front();
        }
        
        // Need sufficient history
        if (history.size() < 5) {
            return false;  // Assume static until proven otherwise
        }
        
        // Calculate position variance
        Eigen::Vector3d mean = Eigen::Vector3d::Zero();
        for (const auto& p : history) {
            mean += p;
        }
        mean /= history.size();
        
        double variance = 0.0;
        for (const auto& p : history) {
            variance += (p - mean).squaredNorm();
        }
        variance /= history.size();
        
        // If variance exceeds threshold, object is moving
        return variance > movement_threshold_;
    }
};

#endif // DYNAMIC_OBJECT_FILTER_H
