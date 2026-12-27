// Copyright 2026 PointToMesh-study contributors
// Licensed under the Apache License, Version 2.0
// Independent exact OBJ topology & self-intersection auditor CLI (runs exact orient3d_exact on ANY .obj!)

#include "p2m/mesh.hpp"
#include "p2m/topology_audit.hpp"

#include <fstream>
#include <iostream>
#include <sstream>
#include <string>

static bool load_obj(const std::string& path, p2m::TriMesh& mesh) {
    mesh.clear();
    std::ifstream is(path);
    if (!is) return false;
    std::string line;
    while (std::getline(is, line)) {
        if (line.size() < 3) continue;
        if (line[0] == 'v' && line[1] == ' ') {
            std::istringstream ss(line.substr(2));
            double x, y, z;
            if (ss >> x >> y >> z) mesh.verts.push_back({x, y, z});
        } else if (line[0] == 'f' && line[1] == ' ') {
            std::istringstream ss(line.substr(2));
            std::vector<uint32_t> idx;
            std::string tok;
            bool ok_face = true;
            while (ss >> tok) {
                size_t sl = tok.find('/');
                int v = 0;
                try {
                    v = std::stoi(sl == std::string::npos ? tok : tok.substr(0, sl));
                } catch (...) {
                    ok_face = false;
                    break;
                }
                if (v < 0) v = static_cast<int>(mesh.verts.size()) + v + 1;
                if (v <= 0 || static_cast<size_t>(v) > mesh.verts.size()) {
                    ok_face = false;
                    break;
                }
                idx.push_back(static_cast<uint32_t>(v - 1));
            }
            if (!ok_face) continue;
            for (size_t k = 1; k + 1 < idx.size(); ++k) {
                mesh.tris.push_back({idx[0], idx[k], idx[k + 1]});
            }
        }
    }
    return true;
}

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "Usage: p2m_audit_obj <mesh.obj>\n";
        return 1;
    }
    p2m::TriMesh m;
    if (!load_obj(argv[1], m)) {
        std::cerr << "Failed to open " << argv[1] << "\n";
        return 1;
    }
    auto a = p2m::audit_mesh_exact(m);
    std::cout << "{\"verts\":" << a.num_verts
              << ",\"tris\":" << a.num_tris
              << ",\"si\":" << a.self_intersections
              << ",\"bnd_e\":" << a.boundary_edges
              << ",\"nme\":" << a.non_manifold_edges
              << ",\"nmv\":" << a.non_manifold_verts
              << ",\"deg\":" << a.degenerate_tris
              << ",\"chi\":" << a.euler_chi
              << ",\"wt\":" << (a.watertight ? "true" : "false")
              << "}\n";
    return 0;
}
