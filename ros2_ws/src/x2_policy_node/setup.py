from setuptools import setup

setup(name="x2_policy_node", version="0.1.0", packages=["x2_policy_node"],
      data_files=[("share/ament_index/resource_index/packages", ["resource/x2_policy_node"]),
                  ("share/x2_policy_node", ["package.xml"])],
      entry_points={"console_scripts": ["policy_node = x2_policy_node.policy_node:main",
                                        "sim_bridge = x2_policy_node.sim_bridge:main"]})
