// 用系統 libfcl 0.7.0（MoveIt 連結的同一個）重現 MoveIt 的窄相：BVHModel<OBBRSSd>、box 用 Boxd、開接觸點。
#include <fcl/fcl.h>
#include <fstream>
#include <iostream>
#include <memory>
using namespace fcl;
std::shared_ptr<CollisionObjectd> load(const std::string& p) {
  std::ifstream f(p); std::string kind; f >> kind; double t[16]; for (double& x : t) f >> x;
  Transform3d T = Transform3d::Identity();
  for (int r = 0; r < 3; ++r) { for (int c = 0; c < 3; ++c) T.linear()(r, c) = t[r * 4 + c]; T.translation()[r] = t[r * 4 + 3]; }
  std::shared_ptr<CollisionGeometryd> g;
  if (kind == "box") { double a, b, c; f >> a >> b >> c; g = std::make_shared<Boxd>(a, b, c); }
  else {
    int nv, nf; f >> nv >> nf; std::vector<Vector3d> v(nv); std::vector<Triangle> tr(nf);
    for (auto& x : v) f >> x[0] >> x[1] >> x[2];
    for (auto& x : tr) { int a, b, c; f >> a >> b >> c; x = Triangle(a, b, c); }
    auto m = std::make_shared<BVHModel<OBBRSSd>>(); m->beginModel(); m->addSubModel(v, tr); m->endModel(); g = m;
  }
  g->computeLocalAABB();
  auto o = std::make_shared<CollisionObjectd>(g, T); o->computeAABB(); return o;
}
int main(int argc, char** argv) {
  std::string d = argv[1];
  const char* A[] = {"forearm_link", "wrist_1_link"};
  const char* B[] = {"right_inner_finger", "right_inner_finger_pad", "right_inner_knuckle", "right_outer_finger"};
  for (auto a : A) for (auto b : B) {
    auto o1 = load(d + "/" + a + ".txt"), o2 = load(d + "/" + b + ".txt");
    for (bool contact : {false, true}) {
      CollisionRequestd req(contact ? 100 : 1, contact); CollisionResultd res; collide(o1.get(), o2.get(), req, res);
      std::cout << a << " <-> " << b << " contact=" << contact << " collide=" << res.isCollision() << " n=" << res.numContacts();
      if (res.numContacts()) { auto c = res.getContact(0); std::cout << " pos=(" << c.pos.transpose() << ") depth=" << c.penetration_depth; }
      std::cout << "\n";
    }
    DistanceRequestd dr; DistanceResultd ds; distance(o1.get(), o2.get(), dr, ds); std::cout << "   distance=" << ds.min_distance << "\n";
  }
}
