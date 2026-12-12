from setuptools import setup
setup(
    name="lfd_manip", version="0.1.0", packages=["lfd_manip"],
    data_files=[("share/ament_index/resource_index/packages", ["resource/lfd_manip"]),
                ("share/lfd_manip", ["package.xml"])],
    install_requires=["setuptools"], zip_safe=True,
    entry_points={"console_scripts": [
        "sim_bridge = lfd_manip.sim_bridge:main",
        "demo_recorder = lfd_manip.demo_recorder:main",
        "bc_policy = lfd_manip.bc_policy:main",
    ]},
)
