#ifndef SEMANTIC_LPGW_H
#define SEMANTIC_LPGW_H

#include <vector>
#include <map>
#include <Eigen/Dense>
#include <pcl/point_cloud.h>
#include <pcl/point_types.h>

// Semantic LPGW descriptor for loop closure detection
class SemanticLPGW {
public:
    SemanticLPGW(int num_sectors = 60, int num_rings = 20, int num_bins = 10,
                 bool use_compression = true, int compressed_dim = 256,
                 int max_database_size = 1000);
    
    // Generate LPGW embedding from semantic point cloud
    Eigen::VectorXf generateEmbedding(
        const pcl::PointCloud<pcl::PointXYZRGB>::Ptr& cloud,
        const std::vector<int>& semantic_labels);
    
    // Compute similarity between two embeddings
    float computeSimilarity(const Eigen::VectorXf& emb1, const Eigen::VectorXf& emb2);
    
    // Find loop closure candidates using ANN
    std::vector<int> findLoopCandidates(
        const Eigen::VectorXf& query_embedding,
        float similarity_threshold = 0.85);
    
    // Add embedding to database
    void addEmbedding(const Eigen::VectorXf& embedding, int frame_id);
    
    // Compress embedding using dimensionality reduction
    Eigen::VectorXf compressEmbedding(const Eigen::VectorXf& full_embedding);
    
    // Verify loop closure with geometric consistency
    bool verifyLoopClosure(int query_frame, int candidate_frame,
                          const Eigen::Isometry3d& query_pose,
                          const Eigen::Isometry3d& candidate_pose);
    
    // Update semantic weights adaptively based on scene
    void updateSemanticWeights(const std::vector<int>& semantic_labels);
    
    // Get embedding dimension
    int getEmbeddingDim() const { return use_compression_ ? compressed_dim_ : embedding_dim_; }
    
    int getDatabaseSize() const { return embedding_database_.size(); }
    
private:
    // Spatial-semantic binning
    struct SpatialBin {
        int sector;  // Angular sector
        int ring;    // Radial ring
        int height;  // Vertical bin
    };
    
    SpatialBin computeSpatialBin(const pcl::PointXYZRGB& point);
    
    // Semantic weighting based on class importance
    float getSemanticWeight(int semantic_class);
    
    // Build histogram descriptor
    void buildHistogram(
        const pcl::PointCloud<pcl::PointXYZRGB>::Ptr& cloud,
        const std::vector<int>& semantic_labels,
        std::map<int, float>& histogram);
    
    // Normalize embedding
    void normalizeEmbedding(Eigen::VectorXf& embedding);
    
    // Parameters
    int num_sectors_;     // Angular divisions
    int num_rings_;       // Radial divisions
    int num_bins_;        // Height divisions
    int embedding_dim_;   // Total descriptor dimension
    
    // Dimensionality reduction parameters
    bool use_compression_;
    int compressed_dim_;
    Eigen::MatrixXf pca_projection_;  // Projection matrix
    
    // Database management
    int max_database_size_;
    void removeRedundantFrame();
    
    // Semantic class weights (higher for stable objects)
    std::map<int, float> semantic_weights_;
    
    // Database of embeddings
    std::vector<Eigen::VectorXf> embedding_database_;
    std::vector<int> frame_ids_;
    
    // ANN search parameters
    float max_search_radius_;
    int min_temporal_distance_;  // Minimum frames between loop candidates
};

#endif // SEMANTIC_LPGW_H
