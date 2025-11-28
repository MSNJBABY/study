# pytorch

1. 在forward中定义模块，无法被加入模型中。可以通过在init函数中声明一个modulelist类，然后在forward函数中实例化。

```python
class model(nn.Module):
    def __init__(self):
        super(model,self).__init__()
        self.fc1 = nn.Linear(10,10)
        self.fc2 = nn.Linear(10,1)
        self.dynameic_model = nn.ModuleList()#可在forward中动态将自定义模型加入模型中
    def forward(self,x):
        #
        fc3 = nn.Linear(1,10)
        self.dynameic_model.append(fc3)
        for model in self.dynameic_model:
            print(model)
        x = self.fc1(x)
        x = self.fc2(x)
        x = fc3(x)
        return x
```

