import numpy as np


class Particles:
    def __init__(self, xpos, ypos, zpos, epot, b_sed, size, capacity=None, n=0):
        self._xpos = xpos
        self._ypos = ypos
        self._zpos = zpos
        self._epot = epot
        self._b_sed = b_sed
        self._size = size
        self.capacity = len(xpos) if capacity is None else capacity
        self._n_p = n

    @classmethod
    def initialize_reservoir(cls, capacity, width, rng=None):
        rng = np.random.default_rng() if rng is None else rng
        xpos = np.zeros(capacity)
        ypos = rng.random(capacity) * width
        zpos = rng.random(capacity)
        epot = np.zeros(capacity)
        b_sed = np.zeros(capacity, dtype=bool)
        size = np.ones(capacity) * 5
        return cls(xpos, ypos, zpos, epot, b_sed, size, capacity=capacity)

    @property
    def n_p(self):
        return self._n_p

    @n_p.setter
    def n_p(self, new_value):
        if new_value > self.capacity:
            raise ValueError(f"n_p out of bounds: {new_value} > capacity({self.capacity}).")
        self._n_p = new_value

    @property
    def xpos(self):
        return self._xpos[:self.n_p]

    @xpos.setter
    def xpos(self, new_value):
        self._xpos[:self.n_p] = new_value

    @property
    def ypos(self):
        return self._ypos[:self.n_p]

    @ypos.setter
    def ypos(self, new_value):
        self._ypos[:self.n_p] = new_value

    @property
    def zpos(self):
        return self._zpos[:self.n_p]

    @zpos.setter
    def zpos(self, new_value):
        self._zpos[:self.n_p] = new_value

    @property
    def epot(self):
        return self._epot[:self.n_p]

    @epot.setter
    def epot(self, new_value):
        self._epot[:self.n_p] = new_value

    @property
    def b_sed(self):
        return self._b_sed[:self.n_p]

    @b_sed.setter
    def b_sed(self, new_value):
        self._b_sed[:self.n_p] = new_value

    @property
    def size(self):
        return self._size[:self.n_p]

    @size.setter
    def size(self, new_value):
        self._size[:self.n_p] = new_value

    @property
    def b_move(self):
        return ~self.b_sed

    @property
    def mass(self):
        return self.size
        # return self.size ** 3

    @property
    def pos(self):
        return np.column_stack((self.xpos, self.ypos, self.zpos))

    def remove(self, mask):
        """Remove particles, e.g. particles out of bound"""
        self._xpos = np.delete(self._xpos, np.argwhere(mask))
        self._ypos = np.delete(self._ypos, np.argwhere(mask))
        self._zpos = np.delete(self._zpos, np.argwhere(mask))
        self._epot = np.delete(self._epot, np.argwhere(mask))
        self._b_sed = np.delete(self._b_sed, np.argwhere(mask))
        self._size = np.delete(self._size, np.argwhere(mask))
        self.n_p -= np.sum(mask)

    def fill_reservoir(self):
        """Appends new particles to the existing ones"""
        ...

    def copy(self):
        p = Particles(
            self.xpos.copy(),
            self.ypos.copy(),
            self.zpos.copy(),
            self.epot.copy(),
            self.b_sed.copy(),
            self.size.copy()
        )
        p.n_p = self.n_p
        return p
