import Sofa

class Cloud(Sofa.Prefab):
    def __init__(self, name, filename="splats/spot.ply"):
        Sofa.Prefab.__init__(self)
        self.name = name
        self.filename = filename
        self.__addSpot()

    def __addSpot(self):
        self.addObject('RequiredPlugin', name="settings", pluginName='Sofa.PointCloud')

        self.addObject("PointCloudContainer", name="container", filename=self.filename)
        self.container.init()


        self.addObject("PointCloudVisualModel", name="visual",
                              indices=self.container.indices.linkpath,
                              geometry=self.container.linkpath,
                              )