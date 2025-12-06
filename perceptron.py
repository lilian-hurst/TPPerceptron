import random

import numpy as np


class PerceptronOnline:
    def __init__(self, inputs,  learning_rate=0.1):
        self.eta = learning_rate
        self.bias = 1
        self.inputs = inputs

        self.weights = []
        for i in range(inputs + 1):
            self.weights.append(random.random() * 2 - 1)

    def activate(self, inputs):
        inputs = np.array(inputs)
        weights = np.array(self.weights)
        total = np.dot(weights, inputs)
        return int(np.heaviside(total, 0))

    def training(self, inputs, desired):
        inputs = inputs + [self.bias]

        guess = self.activate(inputs)

        error = desired - guess

        if error != 0:
            for i in range(len(inputs)):
                self.weights[i] += self.eta * error * inputs[i]


class PerceptronBatch:
    def __init__(self, inputs, learning_rate=0.01):
        self.eta = learning_rate
        self.bias = 1
        self.inputs = inputs

        self.weights = []
        for i in range(inputs + 1):
            self.weights.append(random.random() * 2 - 1)

    def activate(self, inputs):
        inputs = np.array(inputs)
        weights = np.array(self.weights)
        total = np.dot(weights, inputs)
        return int(np.heaviside(total, 0))

    def train_epoch(self, dataset):
        delta_w = [0] * len(self.weights)

        for inputs, target in dataset:
            x = inputs + [self.bias]
            y = self.activate(x)
            error = target - y

            for i in range(len(delta_w)):
                delta_w[i] += self.eta * error * x[i]

        for i in range(len(self.weights)):
            self.weights[i] += delta_w[i]


and_set = ([0,0], 0), ([0,1], 0), ([1,0], 0), ([1,1], 1)
or_set = ([0,0], 0), ([0,1], 1), ([1,0], 1), ([1,1], 1)
xor_set = ([0,0], 0), ([0,1], 1), ([1,0], 1), ([1,1], 0)

if __name__ == '__main__':
    p_and_online = PerceptronOnline(2)
    p_or_online = PerceptronOnline(2)
    p_xor_online = PerceptronOnline(2)

    # BATCH
    p_and_batch = PerceptronBatch(2)
    p_or_batch = PerceptronBatch(2)
    p_xor_batch = PerceptronBatch(2)

    for epoch in range(200):
        for x, t in and_set:
            p_and_online.training(x, t)
        p_and_batch.train_epoch(and_set)

    for epoch in range(200):
        for x, t in or_set:
            p_or_online.training(x, t)
        p_or_batch.train_epoch(or_set)

    for epoch in range(200):
        for x, t in xor_set:
            p_xor_online.training(x, t)
        p_xor_batch.train_epoch(xor_set)

    print("---AND---")
    for x, t in and_set:
        print(x, "Target:", t, "Online:", p_and_online.activate(x + [1]), "Batch:", p_and_batch.activate(x + [1]))

    print("---OR---")
    for x, t in or_set:
        print(x, "Target:", t, "Online:", p_or_online.activate(x + [1]), "Batch:", p_or_batch.activate(x + [1]))

    print("---XOR---")
    for x, t in xor_set:
        print(x, "Target:", t, "Online:", p_xor_online.activate(x + [1]), "Batch:", p_xor_batch.activate(x + [1]))




