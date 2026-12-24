# Run from the repository root:
# python -m master_thesis.baseline.tests.test_v8_model

"""Verify V8 explicit inertials and TPU64 contact-site geometry."""
import xml.etree.ElementTree as ET
import numpy as np
import mujoco
from ..config import DEFAULT_SCENE_XML


def main():
    m = mujoco.MjModel.from_xml_path(str(DEFAULT_SCENE_XML))
    assert (m.nq, m.nv, m.nu) == (17, 16, 10)
    np.testing.assert_allclose(mujoco.mj_getTotalmass(m), 1.26865, atol=1e-10)
    root = ET.parse(DEFAULT_SCENE_XML.with_name("open_duck_mini_v8.xml")).getroot()
    bodies = root.findall(".//body")
    assert len(bodies) == 11
    for b in bodies:
        a = b.find("inertial")
        n = b.attrib["name"]
        i = m.body(n).id
        v = np.fromstring(a.attrib["fullinertia"], sep=" ")
        I = np.array([[v[0], v[3], v[4]],
                      [v[3], v[1], v[5]],
                      [v[4], v[5], v[2]]])
        Q = np.empty(9)
        mujoco.mju_quat2Mat(Q, m.body_iquat[i])
        Q = Q.reshape(3, 3)
        np.testing.assert_allclose(
            Q @ np.diag(m.body_inertia[i]) @ Q.T,
            I, atol=1e-10, rtol=1e-6
        )
        np.testing.assert_allclose(
            m.body_ipos[i], np.fromstring(a.attrib["pos"], sep=" ")
        )
        np.testing.assert_allclose(m.body_mass[i], float(a.attrib["mass"]))

    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, m.key("home").id)
    mujoco.mj_forward(m, d)

    for leg, name in [("L", "left_foot_collision"),
                      ("R", "right_foot_collision")]:
        gid = m.geom(name).id
        k = int(m.geom_dataid[gid])
        assert m.mesh(k).name == leg + "5_foot_bottom_tpu"
        adr = int(m.mesh_graphadr[k])
        n = int(m.mesh_graph[adr])
        assert n == 64
        ids = m.mesh_graph[adr+2+n:adr+2+2*n]
        v = m.mesh_vert[m.mesh_vertadr[k]+ids]
        w = v @ d.geom_xmat[gid].reshape(3, 3).T + d.geom_xpos[gid]
        st = d.site(leg+"6_new")
        p = (w-st.xpos) @ st.xmat.reshape(3, 3)
        ends = []
        for sign in [-1, 1]:
            pts = p[p[:, 0]*sign>0]
            ends.append(pts[pts[:, 2].argmin()])

        center = np.mean(ends, axis=0)
        np.testing.assert_allclose(center, np.zeros(3), atol=2e-6)
        print("PASS", leg, "TPU hull", n,
              "contact midpoint error (mm)", center*1e3)

    print("PASS: all 11 explicit V8 tensors, mass, dimensions, and contact sites")


if __name__ == "__main__":
    main()