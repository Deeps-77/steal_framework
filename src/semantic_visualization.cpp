// Enhanced semantic visualization functions
#include <ros/ros.h>
#include <visualization_msgs/MarkerArray.h>
#include <pcl/point_cloud.h>
#include <pcl/point_types.h>
#include <map>
#include <sstream>
#include <iomanip>

void publishEnhancedSemanticMarkers(
    ros::Publisher& pub,
    const pcl::PointCloud<pcl::PointXYZRGB>::Ptr& cloud,
    const std::vector<int>& semantic_labels,
    const std::vector<float>& confidences) {
    
    if (cloud->empty() || semantic_labels.empty()) return;
    
    visualization_msgs::MarkerArray marker_array;
    
    // Class name mapping
    std::map<int, std::string> class_names = {
        {0, "Background"}, {1, "Person"}, {2, "AGV"}, 
        {3, "Shelf"}, {4, "Box"}, {5, "Forklift"}
    };
    
    // Color mapping per class
    std::map<int, std::vector<float>> class_colors = {
        {0, {0.5, 0.5, 0.5}},  // Gray
        {1, {1.0, 0.0, 0.0}},  // Red - Person
        {2, {0.0, 1.0, 0.0}},  // Green - AGV
        {3, {0.0, 0.0, 1.0}},  // Blue - Shelf
        {4, {1.0, 1.0, 0.0}},  // Yellow - Box
        {5, {1.0, 0.0, 1.0}}   // Magenta - Forklift
    };
    
    // Sample points for text labels (every 150th point to avoid clutter)
    for (size_t i = 0; i < cloud->points.size() && i < semantic_labels.size(); i += 150) {
        if (semantic_labels[i] == 0) continue;  // Skip background
        
        const auto& point = cloud->points[i];
        if (std::isnan(point.x) || std::isnan(point.y) || std::isnan(point.z)) continue;
        
        visualization_msgs::Marker marker;
        marker.header.frame_id = "map";
        marker.header.stamp = ros::Time::now();
        marker.ns = "semantic_labels";
        marker.id = i;
        marker.type = visualization_msgs::Marker::TEXT_VIEW_FACING;
        marker.action = visualization_msgs::Marker::ADD;
        
        marker.pose.position.x = point.x;
        marker.pose.position.y = point.y;
        marker.pose.position.z = point.z + 0.3;  // Offset above point
        marker.pose.orientation.w = 1.0;
        
        marker.scale.z = 0.2;  // Text height
        
        // Set color based on class
        int label = semantic_labels[i];
        if (class_colors.find(label) != class_colors.end()) {
            auto& color = class_colors[label];
            marker.color.r = color[0];
            marker.color.g = color[1];
            marker.color.b = color[2];
            marker.color.a = 0.9;
        } else {
            marker.color.r = 1.0;
            marker.color.g = 1.0;
            marker.color.b = 1.0;
            marker.color.a = 0.9;
        }
        
        // Create label text with confidence
        std::stringstream ss;
        if (class_names.find(label) != class_names.end()) {
            ss << class_names[label];
        } else {
            ss << "Class" << label;
        }
        
        // Add confidence if available
        if (i < confidences.size() && confidences[i] > 0.0) {
            ss << "\n" << std::fixed << std::setprecision(1) 
               << (confidences[i] * 100) << "%";
        }
        
        marker.text = ss.str();
        marker.lifetime = ros::Duration(0.5);  // 0.5s lifetime
        
        marker_array.markers.push_back(marker);
    }
    
    // Publish marker array
    if (!marker_array.markers.empty()) {
        pub.publish(marker_array);
    }
}

void colorPointCloudBySemanticClass(
    pcl::PointCloud<pcl::PointXYZRGB>::Ptr& cloud,
    const std::vector<int>& semantic_labels) {
    
    if (cloud->empty() || semantic_labels.empty()) return;
    
    // Color mapping for semantic classes
    std::map<int, std::tuple<uint8_t, uint8_t, uint8_t>> semantic_colors = {
        {0, {128, 128, 128}},  // Background - gray
        {1, {255, 0, 0}},      // Person - red
        {2, {0, 255, 0}},      // AGV - green
        {3, {0, 0, 255}},      // Shelf - blue
        {4, {255, 255, 0}},    // Box - yellow
        {5, {255, 0, 255}}     // Forklift - magenta
    };
    
    for (size_t i = 0; i < cloud->points.size() && i < semantic_labels.size(); i++) {
        int label = semantic_labels[i];
        
        if (semantic_colors.find(label) != semantic_colors.end()) {
            auto [r, g, b] = semantic_colors[label];
            cloud->points[i].r = r;
            cloud->points[i].g = g;
            cloud->points[i].b = b;
        }
    }
}
