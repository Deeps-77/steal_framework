#include "semantic_lpgw.h"
#include <cmath>
#include <algorithm>
#include <ros/ros.h>

SemanticLPGW::SemanticLPGW(int num_sectors, int num_rings, int num_bins,
                           bool use_compression, int compressed_dim,
                           int max_database_size)
    : num_sectors_(num_sectors), num_rings_(num_rings), num_bins_(num_bins),
      use_compression_(use_compression), compressed_dim_(compressed_dim),
      max_database_size_(max_database_size),
      max_search_radius_(100.0), min_temporal_distance_(50) {
    
    // Calculate embedding dimension: sectors * rings * bins * semantic_classes
    // Using simplified dimension based on spatial bins
    embedding_dim_ = num_sectors_ * num_rings_ * num_bins_;
    
    // Initialize semantic weights (higher for static, distinctive objects)
    semantic_weights_[0] = 0.1;  // background - low weight
    semantic_weights_[1] = 0.8;  // person - medium-high (often present but moves)
    semantic_weights_[2] = 0.9;  // agv - high (distinctive)
    semantic_weights_[3] = 0.7;  // shelf - very high (static, distinctive)
    semantic_weights_[4] = 0.6;  // box - medium
    semantic_weights_[5] = 0.8;  // forklift - high
    
    // Initialize random projection matrix if using compression
    if (use_compression_) {
        pca_projection_ = Eigen::MatrixXf::Random(compressed_dim_, embedding_dim_);
        pca_projection_ /= std::sqrt(embedding_dim_);  // Normalize for stability
    }
    
    ROS_INFO("Semantic LPGW initialized: %d sectors, %d rings, %d bins, full_dim=%d, compressed_dim=%d",
             num_sectors_, num_rings_, num_bins_, embedding_dim_, 
             use_compression_ ? compressed_dim_ : embedding_dim_);
}

SemanticLPGW::SpatialBin SemanticLPGW::computeSpatialBin(const pcl::PointXYZRGB& point) {
    SpatialBin bin;
    
    // Compute angular sector (0 to num_sectors-1)
    float angle = std::atan2(point.y, point.x);
    if (angle < 0) angle += 2.0 * M_PI;
    bin.sector = static_cast<int>((angle / (2.0 * M_PI)) * num_sectors_) % num_sectors_;
    
    // Compute radial ring (0 to num_rings-1)
    float radius = std::sqrt(point.x * point.x + point.y * point.y);
    float max_radius = 10.0;  // Maximum meaningful radius in meters
    bin.ring = std::min(static_cast<int>((radius / max_radius) * num_rings_), num_rings_ - 1);
    
    // Compute height bin (0 to num_bins-1)
    float min_height = -1.0;
    float max_height = 3.0;
    float normalized_height = (point.z - min_height) / (max_height - min_height);
    bin.height = std::min(std::max(static_cast<int>(normalized_height * num_bins_), 0), num_bins_ - 1);
    
    return bin;
}

float SemanticLPGW::getSemanticWeight(int semantic_class) {
    auto it = semantic_weights_.find(semantic_class);
    if (it != semantic_weights_.end()) {
        return it->second;
    }
    return 0.5;  // Default weight for unknown classes
}

void SemanticLPGW::buildHistogram(
    const pcl::PointCloud<pcl::PointXYZRGB>::Ptr& cloud,
    const std::vector<int>& semantic_labels,
    std::map<int, float>& histogram) {
    
    histogram.clear();
    
    for (size_t i = 0; i < cloud->points.size() && i < semantic_labels.size(); ++i) {
        const auto& point = cloud->points[i];
        int semantic_class = semantic_labels[i];
        
        // Skip invalid points and background
        if (std::isnan(point.x) || std::isnan(point.y) || std::isnan(point.z)) continue;
        if (semantic_class <= 0) continue;
        
        // Compute spatial bin
        SpatialBin bin = computeSpatialBin(point);
        
        // Create unique bin index
        int bin_index = bin.sector + bin.ring * num_sectors_ + bin.height * num_sectors_ * num_rings_;
        
        // Weight by semantic class importance
        float weight = getSemanticWeight(semantic_class);
        
        // Accumulate weighted count
        histogram[bin_index] += weight;
    }
}

void SemanticLPGW::normalizeEmbedding(Eigen::VectorXf& embedding) {
    // L2 normalization for robustness to density variations
    float norm = embedding.norm();
    if (norm > 1e-6) {
        embedding /= norm;
    }
}

Eigen::VectorXf SemanticLPGW::generateEmbedding(
    const pcl::PointCloud<pcl::PointXYZRGB>::Ptr& cloud,
    const std::vector<int>& semantic_labels) {
    
    Eigen::VectorXf embedding = Eigen::VectorXf::Zero(embedding_dim_);
    
    if (cloud->empty() || semantic_labels.empty()) {
        ROS_WARN("Empty cloud or semantic labels for LPGW embedding");
        return embedding;
    }
    
    // Build histogram
    std::map<int, float> histogram;
    buildHistogram(cloud, semantic_labels, histogram);
    
    // Convert histogram to vector
    for (const auto& kv : histogram) {
        int idx = kv.first;
        if (idx >= 0 && idx < embedding_dim_) {
            embedding(idx) = kv.second;
        }
    }
    
    // Normalize
    normalizeEmbedding(embedding);
    
    ROS_INFO_THROTTLE(5, "Generated LPGW embedding with %d non-zero bins", 
                     static_cast<int>(histogram.size()));
    
    return embedding;
}

float SemanticLPGW::computeSimilarity(const Eigen::VectorXf& emb1, const Eigen::VectorXf& emb2) {
    // Cosine similarity (since embeddings are normalized)
    float similarity = emb1.dot(emb2);
    return std::max(0.0f, std::min(1.0f, similarity));
}

void SemanticLPGW::addEmbedding(const Eigen::VectorXf& embedding, int frame_id) {
    // Check if database is full
    if (embedding_database_.size() >= static_cast<size_t>(max_database_size_)) {
        removeRedundantFrame();
    }
    
    // Optionally compress embedding before storage
    if (use_compression_ && embedding.size() == embedding_dim_) {
        Eigen::VectorXf compressed = compressEmbedding(embedding);
        embedding_database_.push_back(compressed);
    } else {
        embedding_database_.push_back(embedding);
    }
    
    frame_ids_.push_back(frame_id);
}

std::vector<int> SemanticLPGW::findLoopCandidates(
    const Eigen::VectorXf& query_embedding,
    float similarity_threshold) {
    
    std::vector<int> candidates;
    int current_frame = frame_ids_.empty() ? 0 : frame_ids_.back();
    
    if (embedding_database_.empty()) return candidates;
    
    // Use hierarchical coarse-to-fine search for efficiency
    std::vector<int> coarse_candidates;
    
    // Step 1: Coarse search with subsampled database (every 10th frame)
    for (size_t i = 0; i < embedding_database_.size(); i += 10) {
        int frame_diff = current_frame - frame_ids_[i];
        if (frame_diff < 20) continue;  // Minimum temporal distance
        
        float similarity = computeSimilarity(query_embedding, embedding_database_[i]);
        if (similarity > similarity_threshold - 0.1) {  // Lower threshold for coarse pass
            coarse_candidates.push_back(i);
        }
    }
    
    // Step 2: Fine search around coarse candidates
    std::vector<std::pair<float, int>> similarity_scores;  // <similarity, frame_id>
    
    for (int coarse_idx : coarse_candidates) {
        // Check neighbors within ±10 frames
        for (int offset = -10; offset <= 10; offset++) {
            int idx = coarse_idx + offset;
            if (idx < 0 || idx >= static_cast<int>(embedding_database_.size())) continue;
            
            int frame_diff = current_frame - frame_ids_[idx];
            if (frame_diff < 20) continue;
            
            // Compute similarity
            float similarity = computeSimilarity(query_embedding, embedding_database_[idx]);
            
            if (similarity > similarity_threshold) {
                similarity_scores.push_back(std::make_pair(similarity, frame_ids_[idx]));
            }
        }
    }
    
    // Sort by similarity (descending)
    std::sort(similarity_scores.begin(), similarity_scores.end(),
              [](const std::pair<float, int>& a, const std::pair<float, int>& b) {
                  return a.first > b.first;
              });
    
    // Select top-k candidates (k=5) above minimum threshold (0.5 instead of 0.85)
    float min_threshold = 0.5;  // More relaxed for partial matching
    int max_candidates = 5;
    
    for (size_t i = 0; i < similarity_scores.size() && i < max_candidates; ++i) {
        if (similarity_scores[i].first >= min_threshold) {
            candidates.push_back(similarity_scores[i].second);
            ROS_INFO("Loop candidate found: frame %d, similarity %.3f (rank %zu)", 
                    similarity_scores[i].second, similarity_scores[i].first, i+1);
        }
    }
    
    // If we have good candidates, report statistics
    if (!candidates.empty()) {
        ROS_INFO("Found %zu loop candidates (best: %.3f, threshold: %.3f)",
                candidates.size(), similarity_scores[0].first, min_threshold);
    }
    
    return candidates;
}
