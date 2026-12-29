from setuptools import setup

name = "sparecrop_node"
setup(
    name=name, version="0.1.0", packages=[name],
    data_files=[("share/ament_index/resource_index/packages", [f"resource/{name}"]),
                (f"share/{name}", ["package.xml"]), (f"share/{name}/launch", ["launch/demo.launch.py"])],
    install_requires=["setuptools"], zip_safe=True, maintainer="Aditi Chauhan", license="TODO",
    description="Decides where a simulated sprayer may spray without hitting crops",
    entry_points={"console_scripts": [f"{n} = {name}.{n}:main" for n in ("decision_node", "sprayer_sim", "field_player")]},
)
