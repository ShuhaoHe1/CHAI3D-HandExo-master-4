#pragma once
#include "Eigen/Eigen"
#include <math.h>
#include <iostream>
#include <fstream>
#include <vector>
//#include <string>

//#include <shark/Models/Kernels/GaussianRbfKernel.h>
//#include <shark/Models/Kernels/KernelExpansion.h>
//#include <shark/Core/ISerializable.h>
//#include <boost/archive/text_iarchive.hpp>
//#include <boost/archive/text_oarchive.hpp>
//#include <boost/serialization/serialization.hpp>


#define PI 3.1415926
//using namespace shark;

// 假设每帧的数据是 4 个手指的 3D 坐标
struct Frame {
    double t;
    double data[12]; // [x1,y1,z1, x2,y2,z2, ...]
};

// 计算单个手指三维点的欧式距离
double pointDistance(const double* a, const double* b) {
    double dx = a[0] - b[0];
    double dy = a[1] - b[1];
    double dz = a[2] - b[2];
    return std::sqrt(dx * dx + dy * dy + dz * dz);
}

// 计算某一帧相对于A和B的总距离（8个距离相加）
double frameScore(const Frame& f, const Frame& A, const Frame& B) {
    double score = 0.0;
    for (int i = 0; i < 4; ++i) {
        score += pointDistance(&f.data[i * 3], &A.data[i * 3]); // f vs A
        score += pointDistance(&f.data[i * 3], &B.data[i * 3]); // f vs B
    }
    return score;
}

// 三帧选择方案
std::vector<Frame> select3Frames(const std::vector<Frame>& allFrames) {
    size_t n = allFrames.size();
    if (n < 3) return allFrames;

    // 第1帧 A 和 第3帧 B
    const Frame& A = allFrames.front();
    const Frame& B = allFrames.back();

    // 找第2帧：分数最大的中间帧
    double maxScore = -1.0;
    size_t bestIdx = 1; // 至少从第2帧开始（避开A），也可避开B
    for (size_t i = 1; i < n - 1; ++i) {
        double score = frameScore(allFrames[i], A, B);
        if (score > maxScore) {
            maxScore = score;
            bestIdx = i;
        }
    }

    return { A, allFrames[bestIdx], B };
}
//// 计算两帧之间的总位移
//double frameDistance(const Frame& a, const Frame& b) {
//    double dist = 0.0;
//    for (int i = 0; i < 4; ++i) {
//        double dx = a.data[i * 3] - b.data[i * 3];
//        double dy = a.data[i * 3 + 1] - b.data[i * 3 + 1];
//        double dz = a.data[i * 3 + 2] - b.data[i * 3 + 2];
//        dist += std::sqrt(dx * dx + dy * dy + dz * dz);
//    }
//    return dist;
//}
//
//// 在某段范围内找变化量最大的帧
//size_t pickPeakFrame(const std::vector<Frame>& frames, size_t start, size_t end) {
//    double maxChange = -1.0;
//    size_t bestIdx = start;
//    for (size_t i = start + 1; i <= end && i < frames.size(); ++i) {
//        double change = frameDistance(frames[i], frames[i - 1]);
//        if (change > maxChange) {
//            maxChange = change;
//            bestIdx = i;
//        }
//    }
//    return bestIdx;
//}
//
//// 从一段手势数据（约 200 帧）里选出 3 帧
//std::vector<Frame> select3Frames(const std::vector<Frame>& allFrames) {
//    size_t n = allFrames.size();
//    if (n < 3) return allFrames;
//
//    size_t idx1 = pickPeakFrame(allFrames, 0, n / 3 - 1);
//    size_t idx2 = pickPeakFrame(allFrames, n / 3, 2 * n / 3 - 1);
//    size_t idx3 = pickPeakFrame(allFrames, 2 * n / 3, n - 1);
//
//    return { allFrames[idx1], allFrames[idx2], allFrames[idx3] };
//}

// 计算两个三维向量的夹角（返回弧度）
double angleBetween(double ax, double ay, double az,
    double bx, double by, double bz) {
    // 点积
    double dot = ax * bx + ay * by + az * bz;
    // 模长
    double normA = std::sqrt(ax * ax + ay * ay + az * az);
    double normB = std::sqrt(bx * bx + by * by + bz * bz);

    if (normA == 0.0 || normB == 0.0) {
        throw std::invalid_argument("Zero-length vector has no defined angle.");
    }

    double cosTheta = dot / (normA * normB);

    // 防止浮点误差导致 acos 输入超出 [-1,1]
    if (cosTheta > 1.0) cosTheta = 1.0;
    if (cosTheta < -1.0) cosTheta = -1.0;

    return std::acos(cosTheta); // 弧度
}

// 保存 3 帧到 CSV
void saveGestureToCSV(const std::string& filename, int label, const std::vector<Frame>& gestureFrames) {
    std::ofstream file(filename, std::ios::app);
    if (!file.is_open()) {
        std::cerr << "无法打开文件: " << filename << std::endl;
        return;
    }

    file << label;
    for (const auto& frame : gestureFrames) {
        file << ", " << frame.t;
        for (int i = 0; i < 12; ++i) {
            file << "," << frame.data[i];
        }
    }
    file << "\n";
    file.close();
}

// ========== 特征提取：输入 3 帧 ==========
std::vector<double> extractFeatures3Frames(const std::vector<Frame>& frames3) {
    if (frames3.size() != 3) throw std::runtime_error("Need exactly 3 frames");

    const Frame& f1 = frames3[0];
    const Frame& f2 = frames3[1];
    const Frame& f3 = frames3[2];

    std::vector<double> feat;

    // 位移
    for (int i = 0; i < 12; ++i)
        feat.push_back(abs(f3.data[i] - f2.data[i]) + abs(f2.data[i] - f1.data[i]));

    // 时间间隔
    double dt12 = f2.t - f1.t;
    double dt23 = f3.t - f2.t;
    if (dt12 <= 0 || dt23 <= 0) throw std::runtime_error("Invalid dt");

    // 速度
    for (int i = 0; i < 12; ++i) feat.push_back((f2.data[i] - f1.data[i]) / dt12);
    for (int i = 0; i < 12; ++i) feat.push_back((f3.data[i] - f2.data[i]) / dt23);

    //夹角
    for (int i = 0; i < 12; i += 3) {
        feat.push_back(angleBetween(f1.data[i], f1.data[i + 1], f1.data[i + 2], f2.data[i], f2.data[i + 1], f2.data[i + 2]));
        feat.push_back(angleBetween(f2.data[i], f2.data[i + 1], f2.data[i + 2], f3.data[i], f3.data[i + 1], f3.data[i + 2]));
    }

    // 加速度
    //double dt_avg = 0.5 * (dt12 + dt23);
    //for (int i = 0; i < 12; ++i) {
    //    double v12 = (f2.data[i] - f1.data[i]) / dt12;
    //    double v23 = (f3.data[i] - f2.data[i]) / dt23;
    //    feat.push_back((v23 - v12) / dt_avg);
    //}

    return feat; // 共 44 维
}

// ========== 预测器类 ==========
//class GesturePredictor {
//public:
//    KernelClassifier<RealVector> clf;
//    std::vector<double> mean, stddev;
//    std::size_t D;
//    double motionThreshold = 400;
//
//    GesturePredictor(const std::string& modelFile, const std::string& scalerFile) {
//        clf.decisionFunction().setKernel(new GaussianRbfKernel<>(0.1));
//
//        // 读模型
//        std::ifstream fin(modelFile);
//        TextInArchive ia(fin);
//        clf.read(ia);
//
//        // 读标准化参数
//        std::ifstream sf(scalerFile);
//        sf >> D;
//        mean.resize(D);
//        stddev.resize(D);
//        for (std::size_t j = 0; j < D; ++j) sf >> mean[j];
//        for (std::size_t j = 0; j < D; ++j) sf >> stddev[j];
//    }
//    int predict(const std::vector<Frame>& buffer) {
//        if (buffer.size() < 3) return -1; // 数据不足
//
//        // ===== 前置动作检测 =====
//        //double totalMotion = 0.0;
//        //for (size_t i = 1; i < buffer.size(); ++i)
//        //    totalMotion += frameDistance(buffer[i], buffer[i - 1]);
//        //std::cout << "totalMotion = " << totalMotion << std::endl;
//        //if (totalMotion < motionThreshold)
//        //    return 5; // 无手势
//
//        // ===== 提取特征 =====
//        auto frames3 = select3Frames(buffer);
//        auto feat = extractFeatures3Frames(frames3);
//
//        // ===== 归一化 =====
//        RealVector x(D);
//        for (std::size_t j = 0; j < D; ++j) {
//            if (stddev[j] > 1e-12)
//                x(j) = (feat[j] - mean[j]) / stddev[j];
//            else
//                x(j) = feat[j] - mean[j];
//        }
//
//        unsigned int label = clf(x);
//        return static_cast<int>(label);
//    }
//
//    //int predict(const std::vector<double>& feat) {
//    //    if (feat.size() != D) throw std::runtime_error("Dim mismatch");
//
//    //    RealVector x(D);
//    //    for (std::size_t j = 0; j < D; ++j) {
//    //        if (stddev[j] > 1e-12)
//    //            x(j) = (feat[j] - mean[j]) / stddev[j];
//    //        else
//    //            x(j) = feat[j] - mean[j];
//    //    }
//    //    unsigned int label = clf(x);
//    //    return static_cast<int>(label);
//    //}
//};

// 脉冲检测器类
class PulseDetector {
private:
    int previousValue;
    int lastPeak;  // 存储最近一次检测到的脉冲峰值
    int secondLastPeak;// 上上次检测到的脉冲峰值

public:
    PulseDetector() : previousValue(0), lastPeak(0), secondLastPeak(0) {}

    // 检测脉冲，返回是否检测到新脉冲
    bool detect(int currentValue) {
        bool isNewPulse = false;

        // 检测到从0变为1-4的脉冲
        if (previousValue == 0 && currentValue >= 1 && currentValue <= 4) {
            // 更新峰值存储：先保存上一次峰值，再更新最新峰值
            secondLastPeak = lastPeak;
            lastPeak = currentValue;

            isNewPulse = true;
            //std::cout << "当前峰值: " << lastPeak << ", 上一个峰值: " << secondLastPeak << std::endl;
        }

        previousValue = currentValue;
        return isNewPulse;
    }

    // 获取最近一次检测到的脉冲峰值
    int getLastPeak() const {
        return lastPeak;
    }

    // 获取上上次检测到的脉冲峰值
    int getSecondLastPeak() const {
        return secondLastPeak;
    }

    // 重置检测器状态
    void reset() {
        previousValue = 0;
        lastPeak = 0;
        secondLastPeak = 0;
    }
};

