// Enhanced semanticLoopClosureNode main function with temporal filtering and dynamic object removal
#include <ros/ros.h>
#include <sensor_msgs/PointCloud2.h>
#include <nav_msgs/Odometry.h>
#include <pcl_conversions/pcl_conversions.h>

// Include the visualization functions
extern void publishEnhancedSemanticMarkers(
    ros::Publisher& pub,
    const pcl::PointCloud<pcl::PointXYZRGB>::Ptr& cloud,
    const std::vector<int>& semantic_labels,
    const std::vector<float>& confidences);

extern void colorPointCloudBySemanticClass(
    pcl::PointCloud<pcl::PointXYZRGB>::Ptr& cloud,
    const std::vector<int>& semantic_labels);

// Enhanced loop closure detection with temporal filtering
void enhancedLoopClosureDetection(
    SemanticLPGW* lpgw_detector,
    TemporalSemanticFilter* temporal_filter,
    DynamicObjectFilter* dynamic_filter,
    ros::Publisher& pubSemanticMarkers,
    ros::Publisher& pubFilteredCloud,
    std::queue<sensor_msgs::PointCloud2ConstPtr>& pointCloudBuf,
    std::queue<nav_msgs::OdometryConstPtr>& odometryBuf,
    std::vector<Eigen::Isometry3d>& pose_history,
    std::vector<Eigen::VectorXf>& embedding_history,
    std::vector<LoopClosure>& detected_loops,
    PerformanceMetrics& metrics,
    int& current_frame_id,
    std::mutex& mutex_lock) {
    
    ros::Rate rate(2);  // 2 Hz loop closure detection (reduced for stability)
    int report_interval = 30;  // Print report every 30 frames
    
    while (ros::ok()) {
        if (!pointCloudBuf.empty() && !odometryBuf.empty()) {
            mutex_lock.lock();
            
            // Get synchronized data
            pcl::PointCloud<pcl::PointXYZRGB>::Ptr cloud(new pcl::PointCloud<pcl::PointXYZRGB>());
            pcl::fromROSMsg(*pointCloudBuf.front(), *cloud);
            
            auto odom = odometryBuf.front();
            
            pointCloudBuf.pop();
            odometryBuf.pop();
            
            mutex_lock.unlock();
            
            if (cloud->empty()) {
                rate.sleep();
                continue;
            }
            
            // Convert odometry to pose
            Eigen::Isometry3d pose = Eigen::Isometry3d::Identity();
            pose.translation() = Eigen::Vector3d(
                odom->pose.pose.position.x,
                odom->pose.pose.position.y,
                odom->pose.pose.position.z
            );
            Eigen::Quaterniond q(
                odom->pose.pose.orientation.w,
                odom->pose.pose.orientation.x,
                odom->pose.pose.orientation.y,
                odom->pose.pose.orientation.z
            );
            pose.linear() = q.toRotationMatrix();
            
            // Store pose
            pose_history.push_back(pose);
            
            // Extract semantic labels from RGB values (encoded during semantic fusion)
            std::vector<int> semantic_labels(cloud->size());
            for (size_t i = 0; i < cloud->size(); i++) {
                semantic_labels[i] = static_cast<int>(cloud->points[i].r) % 10;  // Simplified extraction
            }
            
            // Apply temporal filtering for consistency
            auto start_temporal = std::chrono::high_resolution_clock::now();
            std::vector<int> filtered_labels = temporal_filter->filterLabels(semantic_labels);
            auto end_temporal = std::chrono::high_resolution_clock::now();
            
            // Filter dynamic objects
            auto start_dynamic = std::chrono::high_resolution_clock::now();
            dynamic_filter->filterDynamicObjects(cloud, filtered_labels);
            auto end_dynamic = std::chrono::high_resolution_clock::now();
            
            // Remove NaN points after dynamic filtering
            pcl::PointCloud<pcl::PointXYZRGB>::Ptr filtered_cloud(new pcl::PointCloud<pcl::PointXYZRGB>());
            std::vector<int> valid_labels;
            for (size_t i = 0; i < cloud->size(); i++) {
                if (!std::isnan(cloud->points[i].x)) {
                    filtered_cloud->push_back(cloud->points[i]);
                    if (i < filtered_labels.size()) {
                        valid_labels.push_back(filtered_labels[i]);
                    }
                }
            }
            
            // Generate LPGW embedding
            auto start_embed = std::chrono::high_resolution_clock::now();
            Eigen::VectorXf embedding = lpgw_detector->generateEmbedding(filtered_cloud, valid_labels);
            auto end_embed = std::chrono::high_resolution_clock::now();
            
            // Update semantic weights adaptively
            lpgw_detector->updateSemanticWeights(valid_labels);
            
            // Search for loop closures
            auto start_search = std::chrono::high_resolution_clock::now();
            float similarity_threshold = 0.7;
            std::vector<int> loop_candidates = lpgw_detector->findLoopCandidates(embedding, similarity_threshold);
            auto end_search = std::chrono::high_resolution_clock::now();
            
            // Verify loop closures geometrically
            for (int candidate_frame : loop_candidates) {
                if (candidate_frame >= 0 && candidate_frame < static_cast<int>(pose_history.size())) {
                    bool is_valid = lpgw_detector->verifyLoopClosure(
                        current_frame_id, candidate_frame,
                        pose, pose_history[candidate_frame]
                    );
                    
                    if (is_valid) {
                        LoopClosure loop;
                        loop.query_frame = current_frame_id;
                        loop.matched_frame = candidate_frame;
                        loop.similarity = lpgw_detector->computeSimilarity(
                            embedding, embedding_history[candidate_frame]
                        );
                        loop.relative_pose = pose_history[candidate_frame].inverse() * pose;
                        
                        detected_loops.push_back(loop);
                        metrics.successful_detections++;
                        
                        ROS_INFO("✓ Verified loop closure: frame %d <-> %d (similarity: %.3f)",
                                current_frame_id, candidate_frame, loop.similarity);
                    }
                }
            }
            
            // Add embedding to database
            lpgw_detector->addEmbedding(embedding, current_frame_id);
            embedding_history.push_back(embedding);
            
            // Update metrics
            double embed_time = std::chrono::duration<double>(end_embed - start_embed).count();
            double search_time = std::chrono::duration<double>(end_search - start_search).count();
            
            metrics.total_embedding_time += embed_time;
            metrics.total_search_time += search_time;
            metrics.total_queries++;
            metrics.min_search_time = std::min(metrics.min_search_time, search_time);
            metrics.max_search_time = std::max(metrics.max_search_time, search_time);
            metrics.database_size = lpgw_detector->getDatabaseSize();
            
            // Publish enhanced semantic markers with confidences
            std::vector<float> confidences(valid_labels.size(), 0.9f);  // Placeholder
            publishEnhancedSemanticMarkers(pubSemanticMarkers, filtered_cloud, valid_labels, confidences);
            
            // Color and publish filtered point cloud
            colorPointCloudBySemanticClass(filtered_cloud, valid_labels);
            sensor_msgs::PointCloud2 filtered_msg;
            pcl::toROSMsg(*filtered_cloud, filtered_msg);
            filtered_msg.header.frame_id = "map";
            filtered_msg.header.stamp = ros::Time::now();
            pubFilteredCloud.publish(filtered_msg);
            
            // Print performance report periodically
            if (current_frame_id % report_interval == 0 && current_frame_id > 0) {
                ROS_INFO("==== Frame %d Performance ====", current_frame_id);
                ROS_INFO("  Temporal filter: %.2f ms", 
                        std::chrono::duration<double>(end_temporal - start_temporal).count() * 1000.0);
                ROS_INFO("  Dynamic filter: %.2f ms",
                        std::chrono::duration<double>(end_dynamic - start_dynamic).count() * 1000.0);
                ROS_INFO("  Embedding: %.2f ms", embed_time * 1000.0);
                ROS_INFO("  Search: %.2f ms", search_time * 1000.0);
                ROS_INFO("  Database size: %d embeddings", metrics.database_size);
                ROS_INFO("  Loop closures: %d detected", metrics.successful_detections);
                ROS_INFO("  Filtered points: %zu -> %zu", cloud->size(), filtered_cloud->size());
            }
            
            current_frame_id++;
        }
        
        rate.sleep();
    }
}
