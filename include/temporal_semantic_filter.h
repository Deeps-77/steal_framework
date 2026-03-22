#ifndef TEMPORAL_SEMANTIC_FILTER_H
#define TEMPORAL_SEMANTIC_FILTER_H

#include <deque>
#include <vector>
#include <map>
#include <algorithm>
#include <ros/ros.h>

// Temporal consistency filter for semantic labels
class TemporalSemanticFilter {
public:
    TemporalSemanticFilter(int window_size = 5) 
        : window_size_(window_size) {
        ROS_INFO("TemporalSemanticFilter initialized with window size: %d", window_size_);
    }
    
    // Filter semantic labels using temporal majority voting
    std::vector<int> filterLabels(const std::vector<int>& current_labels) {
        label_history_.push_back(current_labels);
        
        // Maintain window size
        if (label_history_.size() > window_size_) {
            label_history_.pop_front();
        }
        
        // Need at least 3 frames for filtering
        if (label_history_.size() < 3) {
            return current_labels;
        }
        
        std::vector<int> filtered(current_labels.size());
        
        // Apply majority voting for each point
        for (size_t i = 0; i < current_labels.size(); i++) {
            std::map<int, int> votes;
            
            // Collect votes from history
            for (const auto& frame : label_history_) {
                if (i < frame.size()) {
                    votes[frame[i]]++;
                }
            }
            
            // Find label with most votes
            if (!votes.empty()) {
                filtered[i] = std::max_element(votes.begin(), votes.end(),
                    [](const auto& a, const auto& b) { 
                        return a.second < b.second; 
                    })->first;
            } else {
                filtered[i] = current_labels[i];
            }
        }
        
        return filtered;
    }
    
    void reset() {
        label_history_.clear();
    }
    
    int getHistorySize() const {
        return label_history_.size();
    }
    
private:
    std::deque<std::vector<int>> label_history_;
    int window_size_;
};

#endif // TEMPORAL_SEMANTIC_FILTER_H
