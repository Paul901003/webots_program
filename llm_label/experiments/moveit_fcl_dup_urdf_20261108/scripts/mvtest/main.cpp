// 診斷：用 MoveIt 2.12.4 函式庫本身載入機器人、印出內部網格範圍、直接做 FCL 自碰撞檢查（不經 move_group）。只印出。
#include <moveit/robot_model/robot_model.hpp>
#include <moveit/robot_state/robot_state.hpp>
#include <moveit/planning_scene/planning_scene.hpp>
#include <moveit/collision_detection_fcl/collision_detector_allocator_fcl.hpp>
#include <geometric_shapes/shapes.h>
#include <urdf_parser/urdf_parser.h>
#include <srdfdom/model.h>
#include <moveit/collision_detection_fcl/collision_common.hpp>
#include <fcl/fcl.h>
#include <fstream>
#include <sstream>
#include <iostream>
static std::string rd(const char* p) { std::ifstream f(p); std::stringstream s; s << f.rdbuf(); return s.str(); }
int main(int argc, char** argv) {
  auto u = urdf::parseURDF(rd(argv[1]));
  auto s = std::make_shared<srdf::Model>(); s->initString(*u, rd(argv[2]));
  auto model = std::make_shared<moveit::core::RobotModel>(u, s);
  {
    auto& L = model->getLinkModelsWithCollisionGeometry();
    std::cout << "links_with_geom=" << L.size() << " all_links=" << model->getLinkModelCount() << " geometry_count=" << model->getLinkGeometryCount() << "\n";
    std::map<std::string,int> cnt; for (auto l : L) cnt[l->getName()]++;
    for (auto& kv : cnt) if (kv.second > 1) std::cout << "  dup " << kv.first << " x" << kv.second << "\n";
    for (auto l : L) std::cout << "  " << l->getName() << " ptr=" << l << " first_idx=" << l->getFirstCollisionBodyTransformIndex() << "\n";
  }
  std::cout << "root_link=" << model->getRootLink()->getName() << " root_joint=" << model->getRootJoint()->getName() << " joints=" << model->getJointModelCount() << " variables=" << model->getVariableCount() << "\n";
  for (auto j : model->getJointModels()) if (j->getName().find("world") != std::string::npos || j->getName().find("base") != std::string::npos)
    std::cout << "  joint " << j->getName() << " parent=" << (j->getParentLinkModel() ? j->getParentLinkModel()->getName() : "-") << " child=" << j->getChildLinkModel()->getName() << " ptr=" << j << "\n";
  planning_scene::PlanningScene ps(model);
  ps.allocateCollisionDetector(collision_detection::CollisionDetectorAllocatorFCL::create());
  std::cout << "collision detector: " << ps.getCollisionDetectorName() << "\n";
  moveit::core::RobotState st(model); st.setToDefaultValues();
  std::vector<std::string> J = {"shoulder_pan_joint","shoulder_lift_joint","elbow_joint","wrist_1_joint","wrist_2_joint","wrist_3_joint"};
  for (int i = 0; i < 6; ++i) st.setVariablePosition(J[i], std::stod(argv[3 + i]) * M_PI / 180.0);
  st.setVariablePosition("finger_joint", 0.0); st.update();
  for (auto l : model->getLinkModelsWithCollisionGeometry()) if (l->getName() == "forearm_link" || l->getName() == "right_inner_finger")
    std::cout << "  copy " << l->getName() << " ptr=" << l << " parent_joint=" << l->getParentJointModel()->getName() << " (" << l->getParentJointModel() << ") pos=(" << st.getGlobalLinkTransform(l).translation().transpose() << ")\n";
  for (const char* ln : {"forearm_link", "wrist_1_link", "right_inner_finger", "right_inner_knuckle", "right_outer_finger"}) {
    auto lm = model->getLinkModel(ln);
    for (size_t j = 0; j < lm->getShapes().size(); ++j) {
      auto sh = lm->getShapes()[j];
      const Eigen::Isometry3d& T = st.getCollisionBodyTransform(lm, j);
      std::cout << ln << " shape" << j << " type=" << sh->type;
      if (sh->type == shapes::MESH) {
        auto m = static_cast<const shapes::Mesh*>(sh.get());
        Eigen::Vector3d lo(1e9, 1e9, 1e9), hi(-1e9, -1e9, -1e9), llo = lo, lhi = hi;
        for (unsigned v = 0; v < m->vertex_count; ++v) {
          Eigen::Vector3d p(m->vertices[3 * v], m->vertices[3 * v + 1], m->vertices[3 * v + 2]);
          llo = llo.cwiseMin(p); lhi = lhi.cwiseMax(p);
          Eigen::Vector3d w = T * p; lo = lo.cwiseMin(w); hi = hi.cwiseMax(w);
        }
        std::cout << " verts=" << m->vertex_count << " tris=" << m->triangle_count << " local_ext=(" << (lhi - llo).transpose()
                  << ") world_min=(" << lo.transpose() << ") world_max=(" << hi.transpose() << ")";
      }
      std::cout << " shape_ptr=" << sh.get() << "\n";
    }
  }

  // ── 切分：用 MoveIt 自己建的 FCL 幾何（createCollisionGeometry）直接呼叫 fcl ──
  auto mk = [&](const char* ln) {
    auto lm = model->getLinkModel(ln);
    auto g = collision_detection::createCollisionGeometry(lm->getShapes()[0], lm, 0);
    fcl::Transform3d tf; collision_detection::transform2fcl(st.getCollisionBodyTransform(lm, 0), tf);
    auto o = std::make_shared<fcl::CollisionObjectd>(g->collision_geometry_, tf); o->computeAABB();
    return std::make_pair(g, o);
  };
  for (const char* b : {"right_inner_finger", "right_inner_knuckle", "right_outer_finger"}) {
    auto A = mk("forearm_link"), Bo = mk(b);
    fcl::CollisionRequestd r1(1, false), r2(50, true); fcl::CollisionResultd s1, s2;
    fcl::collide(A.second.get(), Bo.second.get(), r1, s1); fcl::collide(A.second.get(), Bo.second.get(), r2, s2);
    std::cout << "direct fcl forearm<->" << b << " bool=" << s1.isCollision() << " contact_mode=" << s2.isCollision()
              << " aabb_overlap=" << A.second->getAABB().overlap(Bo.second->getAABB())
              << " forearm_aabb_z=[" << A.second->getAABB().min_[2] << "," << A.second->getAABB().max_[2] << "]"
              << " other_aabb_z=[" << Bo.second->getAABB().min_[2] << "," << Bo.second->getAABB().max_[2] << "]\n";
  }

  // ── 照 MoveIt 流程：所有連桿進 DynamicAABBTree，自己記名字 vs userData 名字 ──
  {
    struct Rec { std::string mine; };
    std::vector<std::shared_ptr<fcl::CollisionObjectd>> objs; std::map<fcl::CollisionObjectd*, std::string> mine;
    std::vector<collision_detection::FCLGeometryConstPtr> keep;
    for (auto lm : model->getLinkModelsWithCollisionGeometry())
      for (size_t j = 0; j < lm->getShapes().size(); ++j) {
        auto g = collision_detection::createCollisionGeometry(lm->getShapes()[j], lm, j); keep.push_back(g);
        fcl::Transform3d tf; collision_detection::transform2fcl(st.getCollisionBodyTransform(lm, j), tf);
        auto o = std::make_shared<fcl::CollisionObjectd>(g->collision_geometry_, tf); o->computeAABB();
        objs.push_back(o); mine[o.get()] = lm->getName();
      }
    std::cout << "objects=" << objs.size() << "\n";
    for (auto lm : model->getLinkModelsWithCollisionGeometry()) std::cout << "  link " << lm->getName() << " shapes=" << lm->getShapes().size() << "\n";
    fcl::DynamicAABBTreeCollisionManagerd mgr; for (auto& o : objs) mgr.registerObject(o.get()); mgr.setup();
    struct D { std::map<fcl::CollisionObjectd*, std::string>* m; } d{ &mine };
    mgr.collide(&d, [](fcl::CollisionObjectd* a, fcl::CollisionObjectd* b, void* dd) {
      auto* m = static_cast<D*>(dd)->m;
      fcl::CollisionResultd r; fcl::collide(a, b, fcl::CollisionRequestd(100, true), r);
      auto ua = static_cast<const collision_detection::CollisionGeometryData*>(a->collisionGeometry()->getUserData());
      auto ub = static_cast<const collision_detection::CollisionGeometryData*>(b->collisionGeometry()->getUserData());
      bool fa = (*m)[a] == "forearm_link" || (*m)[b] == "forearm_link" || ua->getID() == "forearm_link" || ub->getID() == "forearm_link";
      if (r.isCollision() && fa) {
        fcl::CollisionResultd r2; fcl::collide(a, b, fcl::CollisionRequestd(100, true), r2);
        fcl::CollisionResultd r3; fcl::collide(b, a, fcl::CollisionRequestd(100, true), r3);
        std::cout << "  mgr hit: mine=(" << (*m)[a] << "," << (*m)[b] << ") userData=(" << ua->getID() << "," << ub->getID() << ") ptr=(" << a << "," << b
                  << ") geom=(" << a->collisionGeometry().get() << "," << b->collisionGeometry().get() << ") n=" << r.numContacts()
                  << " pos0=(" << r.getContact(0).pos.transpose() << ") again=" << r2.isCollision() << " swapped=" << r3.isCollision() << "\n"; }
      return false; });
    std::cout << "manager self-collide done\n";
  }
  collision_detection::CollisionRequest req; req.contacts = true; req.max_contacts = 50; req.max_contacts_per_pair = 1; req.group_name = "ur5e_arm";
  collision_detection::CollisionResult res;
  ps.checkSelfCollision(req, res, st);
  std::cout << "self collision=" << res.collision << " contacts=" << res.contact_count << "\n";
  for (auto& kv : res.contacts) for (auto& c : kv.second)
    std::cout << "  " << kv.first.first << " <-> " << kv.first.second << " depth=" << c.depth << " pos=(" << c.pos.transpose() << ")\n";
  collision_detection::CollisionResult res2;
  ps.checkSelfCollision(req, res2, st, ps.getAllowedCollisionMatrix());
  std::cout << "self collision (scene ACM)=" << res2.collision << " contacts=" << res2.contact_count << "\n";
  for (auto& kv : res2.contacts) for (auto& c : kv.second)
    std::cout << "  " << kv.first.first << " <-> " << kv.first.second << " depth=" << c.depth << "\n";
}
