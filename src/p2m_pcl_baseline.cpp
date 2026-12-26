// Copyright 2026 PointToMesh-study contributors
// Licensed under the Apache License, Version 2.0
// External Baseline Wrapper for PCL (Point Cloud Library, BSD-3-Clause):
//   - pcl::GreedyProjectionTriangulation (GP3)
//   - pcl::Poisson (depth=8)
//   - pcl::MarchingCubesHoppe (grid=64^3)

#include "p2m/io_pointcloud.hpp"

#include <pcl/PolygonMesh.h>
#include <pcl/features/normal_3d_omp.h>
#include <pcl/point_types.h>
#include <pcl/search/kdtree.h>
#include <pcl/surface/gp3.h>
#include <pcl/surface/marching_cubes_hoppe.h>
#include <pcl/surface/poisson.h>

#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>

static double estimate_mean_nn_dist(const pcl::PointCloud<pcl::PointNormal>::Ptr& cloud) {
    pcl::search::KdTree<pcl::PointNormal> tree;
    tree.setInputCloud(cloud);
    double sum = 0.0;
    size_t cnt = 0;
    size_t step = std::max<size_t>(1, cloud->size() / 2000);
    std::vector<int> idx(2);
    std::vector<float> sqd(2);
    for (size_t i = 0; i < cloud->size(); i += step) {
        if (tree.nearestKSearch(cloud->points[i], 2, idx, sqd) == 2) {
            sum += std::sqrt(static_cast<double>(sqd[1]));
            ++cnt;
        }
    }
    return (cnt > 0) ? (sum / static_cast<double>(cnt)) : 0.01;
}

static void save_polygon_mesh_obj(const pcl::PolygonMesh& pm, const std::string& out_path) {
    pcl::PointCloud<pcl::PointXYZ> verts;
    pcl::fromPCLPointCloud2(pm.cloud, verts);
    std::ofstream os(out_path);
    os << std::setprecision(10);
    for (const auto& p : verts.points) {
        os << "v " << p.x << " " << p.y << " " << p.z << "\n";
    }
    for (const auto& poly : pm.polygons) {
        if (poly.vertices.size() < 3) continue;
        for (size_t k = 1; k + 1 < poly.vertices.size(); ++k) {
            os << "f " << (poly.vertices[0] + 1) << " "
               << (poly.vertices[k] + 1) << " "
               << (poly.vertices[k + 1] + 1) << "\n";
        }
    }
}

int main(int argc, char** argv) {
    std::string ply_path, out_obj, method = "gp3";
    int poisson_depth = 8;
    int mc_res = 64;
    bool estimate_nrm = false;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--ply" && i + 1 < argc) ply_path = argv[++i];
        else if (a == "--out" && i + 1 < argc) out_obj = argv[++i];
        else if (a == "--method" && i + 1 < argc) method = argv[++i];
        else if (a == "--depth" && i + 1 < argc) poisson_depth = std::stoi(argv[++i]);
        else if (a == "--res" && i + 1 < argc) mc_res = std::stoi(argv[++i]);
        else if (a == "--estimate-normals") estimate_nrm = true;
    }

    p2m::PointCloud p2m_pc;
    if (!p2m::load_ply_points(ply_path, p2m_pc) || p2m_pc.points.empty()) {
        std::cerr << "Failed to load PLY: " << ply_path << "\n";
        return 1;
    }

    auto cloud = pcl::make_shared<pcl::PointCloud<pcl::PointNormal>>();
    auto t0 = std::chrono::steady_clock::now();

    if (estimate_nrm || !p2m_pc.has_normals) {
        auto xyz = pcl::make_shared<pcl::PointCloud<pcl::PointXYZ>>();
        xyz->resize(p2m_pc.points.size());
        for (size_t i = 0; i < p2m_pc.points.size(); ++i) {
            xyz->points[i].x = static_cast<float>(p2m_pc.points[i].x);
            xyz->points[i].y = static_cast<float>(p2m_pc.points[i].y);
            xyz->points[i].z = static_cast<float>(p2m_pc.points[i].z);
        }
        auto nrms = pcl::make_shared<pcl::PointCloud<pcl::Normal>>();
        pcl::NormalEstimationOMP<pcl::PointXYZ, pcl::Normal> ne;
        auto tree = pcl::make_shared<pcl::search::KdTree<pcl::PointXYZ>>();
        tree->setInputCloud(xyz);
        ne.setInputCloud(xyz);
        ne.setSearchMethod(tree);
        ne.setKSearch(16);
        ne.compute(*nrms);
        cloud->resize(xyz->size());
        for (size_t i = 0; i < xyz->size(); ++i) {
            auto& pt = cloud->points[i];
            pt.x = xyz->points[i].x; pt.y = xyz->points[i].y; pt.z = xyz->points[i].z;
            pt.normal_x = nrms->points[i].normal_x;
            pt.normal_y = nrms->points[i].normal_y;
            pt.normal_z = nrms->points[i].normal_z;
            pt.curvature = nrms->points[i].curvature;
        }
    } else {
        cloud->resize(p2m_pc.points.size());
        for (size_t i = 0; i < p2m_pc.points.size(); ++i) {
            auto& pt = cloud->points[i];
            pt.x = static_cast<float>(p2m_pc.points[i].x);
            pt.y = static_cast<float>(p2m_pc.points[i].y);
            pt.z = static_cast<float>(p2m_pc.points[i].z);
            pt.normal_x = static_cast<float>(p2m_pc.normals[i].x);
            pt.normal_y = static_cast<float>(p2m_pc.normals[i].y);
            pt.normal_z = static_cast<float>(p2m_pc.normals[i].z);
            pt.curvature = 0.0f;
        }
    }

    auto tree = pcl::make_shared<pcl::search::KdTree<pcl::PointNormal>>();
    tree->setInputCloud(cloud);

    pcl::PolygonMesh triangles;
    if (method == "gp3") {
        double avg_d = estimate_mean_nn_dist(cloud);
        pcl::GreedyProjectionTriangulation<pcl::PointNormal> gp3;
        gp3.setSearchRadius(avg_d * 6.0);
        gp3.setMu(2.5);
        gp3.setMaximumNearestNeighbors(100);
        gp3.setMaximumSurfaceAngle(M_PI / 4.0);  // 45 deg
        gp3.setMinimumAngle(M_PI / 18.0);        // 10 deg
        gp3.setMaximumAngle(2.0 * M_PI / 3.0);   // 120 deg
        gp3.setNormalConsistency(false);
        gp3.setInputCloud(cloud);
        gp3.setSearchMethod(tree);
        gp3.reconstruct(triangles);
    } else if (method == "poisson") {
        pcl::Poisson<pcl::PointNormal> poisson;
        poisson.setDepth(poisson_depth);
        poisson.setSamplesPerNode(1.5f);
        poisson.setInputCloud(cloud);
        poisson.reconstruct(triangles);
    } else if (method == "mchoppe") {
        pcl::MarchingCubesHoppe<pcl::PointNormal> mc;
        mc.setIsoLevel(0.0f);
        mc.setGridResolution(mc_res, mc_res, mc_res);
        mc.setPercentageExtendGrid(0.05f);
        mc.setInputCloud(cloud);
        mc.setSearchMethod(tree);
        mc.reconstruct(triangles);
    } else {
        std::cerr << "Unknown PCL method: " << method << "\n";
        return 1;
    }

    auto t1 = std::chrono::steady_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    save_polygon_mesh_obj(triangles, out_obj);

    std::cout << "{\"method\":\"PCL_" << method
              << "\",\"time_ms\":" << std::fixed << std::setprecision(2) << ms
              << ",\"polys\":" << triangles.polygons.size() << "}\n";
    return 0;
}
