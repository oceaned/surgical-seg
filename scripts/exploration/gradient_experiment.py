import torch

# One "model" with a single weight w: prediction = w * x.
# For x = 2 the right answer is y = 6, so training should find w = 3.
x = torch.tensor(2.0)
y = torch.tensor(6.0)


def train(lr, steps=5):
    print(f"\nlearning rate = {lr}")
    w = torch.tensor(0.0, requires_grad=True)
    optimizer = torch.optim.SGD([w], lr=lr)
    for step in range(steps):
        w_before = w.item()
        optimizer.zero_grad()
        prediction = w * x
        loss = (prediction - y) ** 2
        loss.backward()
        assert w.grad is not None      # backward() has just filled it
        optimizer.step()
        print(f"step {step}: w = {w_before:7.3f}  loss = {loss.item():8.3f}  "
              f"gradient = {w.grad.item():8.3f}  ->  new w = {w.item():7.3f}")


train(lr=0.1)
train(lr=0.01)
train(lr=0.3)