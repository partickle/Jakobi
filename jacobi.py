from sympy import symbols, simplify, Add, Mul

# базис
basis7 = symbols("e1:8")
e1, e2, e3, e4, e5, e6, e7 = basis7

# символические параметры
a, b, c, d = symbols("a b c d")


class LieAlgebra:
    def __init__(self, basis):
        self.basis = basis
        self.commutators = {}

        # задание фиксированной части в конструкторе
        self.set_commutator(e1, e3, e5)
        self.set_commutator(e2, e4, e5)

    def set_commutator(self, x, y, expr):
        if x == y:
            return
        self.commutators[(x, y)] = expr
        self.commutators[(y, x)] = -expr

    def commutator(self, x, y):
        # 1) базисные элементы
        if isinstance(x, type(self.basis[0])) and isinstance(y, type(
                self.basis[0])):
            return self.commutators.get((x, y), 0)

        # 2) линейность по y: [x, y1+y2+...] = Σ [x, yi]
        if isinstance(y, Add):
            return sum(self.commutator(x, arg) for arg in y.args)

        # 3) линейность по x: [x1+x2, y] = Σ [xi, y]
        if isinstance(x, Add):
            return sum(self.commutator(arg, y) for arg in x.args)

        # 4) числовые коэффициенты: [c*x, y] = c*[x, y]
        if isinstance(x, Mul):
            coeff, term = x.as_independent(*self.basis)
            if term == x:  # защита от зацикливания
                return 0
            return coeff * self.commutator(term, y)

        if isinstance(y, Mul):
            coeff, term = y.as_independent(*self.basis)
            if term == y:  # защита от зацикливания
                return 0
            return coeff * self.commutator(x, term)

        # остальные случаи считаем 0
        return 0

    def jacobi(self, x, y, z):
        # раскрываем выражения заранее, включая коэффициенты
        x = x.expand()
        y = y.expand()
        z = z.expand()
        return simplify(
            self.commutator(x, self.commutator(y, z)) +
            self.commutator(y, self.commutator(z, x)) +
            self.commutator(z, self.commutator(x, y))
        )

    def check_all_jacobi(self):
        from itertools import combinations
        ok = True
        for i, j, k in combinations(self.basis, 3):
            res = self.jacobi(i, j, k)
            if res != 0:
                print(f"Нарушение для ({i},{j},{k}): {res}")
                ok = False
        if ok:
            print("Тождество Якоби выполняется для всех троек.")


# создаем алгебру
L = LieAlgebra(basis7)

# наш вариант
L.set_commutator(e1, e6, -e1 - b * e4)
L.set_commutator(e2, e6, -b * e3 - e2)
L.set_commutator(e3, e6, b * e2 - e3)
L.set_commutator(e4, e6, b * e1 - e4)
L.set_commutator(e5, e6, -2 * e5)

L.set_commutator(e1, e7, -e1)
L.set_commutator(e2, e7, e2)
L.set_commutator(e3, e7, e3)
L.set_commutator(e4, e7, -e4)

# проверка конкретной тройки
triple = (e1, e2, e6)

print(f"Якоби для {triple}: {L.jacobi(*triple)}")

# проверка всех троек
L.check_all_jacobi()
