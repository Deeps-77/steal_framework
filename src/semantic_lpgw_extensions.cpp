// Additional implementations for semantic_lpgw enhancements
#include "semantic_lpgw.h"
#include <cmath>
#include <ros/ros.h>

Eigen::VectorXf SemanticLPGW::compressEmbedding(const Eigen::VectorXf& full_embedding) {
    if (!use_compression_ || full_embedding.size() != embedding_dim_) {
        return full_embedding;
    }
    
    // Apply random projection (Johnson-Lindenstrauss transform)
    Eigen::VectorXf compressed = pca_projection_ * full_embedding;
    
    // Re-normalize after projection
    float norm = compressed.norm();
    if (norm > 1e-6) {
        compressed /= norm;
    }
    
    return compressed;
}

bool SemanticLPGW::verifyLoopClosure(
    int query_frame, int candidate_frame,
    const Eigen::Isometry3d& query_pose,
    const Eigen::Isometry3d& candidate_pose) {
    
    // Compute relative transformation
    Eigen::Isometry3d relative_pose = candidate_pose.inverse() * query_pose;
    
    double translation_norm = relative_pose.translation().norm();
    double rotation_angle = Eigen::AngleAxisd(relative_pose.rotation()).angle();
    
    // Check geometric consistency constraints
    // Loop closure should have reasonable relative motion
    if (translation_norm > 5.0) {  // More than 5m apart
        ROS_WARN("Loop closure rejected: translation too large (%.2fm)", translation_norm);
        return false;
    }
    
    // Check for degenerate rotation
    if (rotation_angle > M_PI * 0.9) {  // > 162 degrees (allow some flexibility)
        ROS_WARN("Loop closure rejected: excessive rotation (%.2f rad)", rotation_angle);
        return false;
    }
    
    // Additional check: similar altitude (z-axis)
    double z_diff = std::abs(query_pose.translation().z() - candidate_pose.translation().z());
    if (z_diff > 2.0) {  // More than 2m height difference
        ROS_WARN("Loop closure rejected: large height difference (%.2fm)", z_diff);
        return false;
    }
    
    return true;
}

void SemanticLPGW::updateSemanticWeights(const std::vector<int>& semantic_labels) {
    if (semantic_labels.empty()) return;
    
    // Count class frequencies in current scene
    std::map<int, int> class_counts;
    for (int label : semantic_labels) {
        if (label > 0) {  // Skip background
            class_counts[label]++;
        }
    }
    
    if (class_counts.empty()) return;
    
    int total_points = 0;
    for (const auto& kv : class_counts) {
        total_points += kv.second;
    }
    
    // Update weights based on inverse frequency (rare = more distinctive)
    for (auto& kv : semantic_weights_) {
        int class_id = kv.first;
        
        if (class_counts.find(class_id) != class_counts.end()) {
            float frequency = static_cast<float>(class_counts[class_id]) / total_points;
            
            // Inverse frequency weighting for rare but present classes
            if (frequency > 0.01 && frequency < 0.15) {  // Between 1% and 15%
                // Increase weight for rare, distinctive objects
                kv.second = std::min(2.0f, 0.5f + 1.0f / frequency);
            }
        }
    }
    
    ROS_INFO_THROTTLE(30, "Updated semantic weights based on scene statistics");
}

void SemanticLPGW::removeRedundantFrame() {
    if (embedding_database_.size() < 30) return;  // Need sufficient history
    
    // Find most redundant frame (highest avg similarity to neighbors)
    int most_redundant_idx = 10;  // Start after first few frames
    float max_avg_similarity = 0.0;
    
    // Sample every 10th frame for efficiency
    for (size_t i = 20; i < embedding_database_.size() - 20; i += 10) {
        float avg_sim = 0.0;
        int neighbor_count = 0;
        
        // Check similarity to nearby frames
        for (int offset = -10; offset <= 10; offset += 5) {
            if (offset == 0) continue;
            
            int neighbor_idx = i + offset;
            if (neighbor_idx >= 0 && neighbor_idx < static_cast<int>(embedding_database_.size())) {
                avg_sim += computeSimilarity(embedding_database_[i], 
                                            embedding_database_[neighbor_idx]);
                neighbor_count++;
            }
        }
        
        if (neighbor_count > 0) {
            avg_sim /= neighbor_count;
            
            if (avg_sim > max_avg_similarity) {
                max_avg_similarity = avg_sim;
                most_redundant_idx = i;
            }
        }
    }
    
    // Remove redundant frame to free memory
    embedding_database_.erase(embedding_database_.begin() + most_redundant_idx);
    frame_ids_.erase(frame_ids_.begin() + most_redundant_idx);
    
    ROS_INFO_THROTTLE(30, "Removed redundant frame %d (similarity: %.3f), DB size: %d", 
                     most_redundant_idx, max_avg_similarity, (int)embedding_database_.size());
}
