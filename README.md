<p align="center">
  <img src="docs/assets/banner.svg" width="100%" alt="AxiomML. Understand. Derive. Implement. Beside the title, a white gradient descent path zigzags down a glowing blue wireframe bowl.">
</p>

<p align="center">
  <a href="https://github.com/PiyushKumar74110/AxiomML/actions/workflows/tests.yml"><img src="https://github.com/PiyushKumar74110/AxiomML/actions/workflows/tests.yml/badge.svg" alt="Test status"></a>
  <img src="https://img.shields.io/badge/python-3.11%2B-2f7bff?labelColor=05070d" alt="Python 3.11 or newer">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-2f7bff?labelColor=05070d" alt="MIT license"></a>
</p>

<p align="center">
  <b>Machine learning, built up from its mathematics.</b><br>
  Every algorithm written from scratch, in Python small enough to read in one sitting.
</p>

<p align="center">
  <a href="#from-formula-to-code">Formula to code</a> ·
  <a href="#get-started">Get started</a> ·
  <a href="#the-map">The map</a> ·
  <a href="#contributing">Contributing</a>
</p>

---

## The picture above is real

The blue bowl is $f(x, y) = x^2 + 3y^2$. The white line is gradient descent
finding its way to the bottom, with every step computed by AxiomML. Here is the
whole thing:

```python
import numpy as np

from axiomml.foundations.calculus.derivatives import gradient


def f(p):
    return p[0] ** 2 + 3 * p[1] ** 2


point = np.array([2.5, 1.3])
for _ in range(12):
    point = point - 0.28 * gradient(f, point)

print(f(point) < 0.001)  # True: it found the bottom of the bowl
```

It zigzags because the bowl is steeper in one direction than the other. Change
`0.28` to `0.1` and the path stops overshooting. Change it to `0.34` and it flies
off. That is what this project is for: ideas you can poke at.

## From formula to code

The artwork in this section is made from the library's own output, too.

### Slopes, without calculus

<img src="docs/assets/tangents.svg" width="100%" alt="Short blue tangent lines that together trace a sine wave, with one tangent highlighted in white.">

<sub>Nobody drew this sine wave. It appears from 133 tangent lines. The white one is the slope computed below.</sub>

> *How steep is a function, if all you can do is evaluate it?*

$$f'(x) \approx \frac{f(x + h) - f(x - h)}{2h}$$

```python
import math

from axiomml.foundations.calculus.derivatives import central_difference

print(central_difference(math.sin, 0.5))  # approximately cos(0.5) = 0.87758
```

Read more in the [numerical differentiation guide](docs/numerical_differentiation.md).

### Decision trees

<img src="docs/assets/tree.svg" width="100%" alt="Dark and bright blue rectangles approximating a wavy boundary between two kinds of points.">

<sub>A tree can only cut straight across or straight down, so it builds a curve out of rectangles.</sub>

> *Which question splits the data most cleanly?*

$$\text{Gini}(y) = 1 - \sum_k p_k^2$$

```python
from axiomml.machine_learning.classification import DecisionTreeClassifier

X = [[1.0, 2.0], [1.5, 1.8], [5.0, 8.0], [6.0, 9.0]]
y = [0, 0, 1, 1]

tree = DecisionTreeClassifier(criterion="gini", max_depth=3).fit(X, y)
print(tree.predict([[1.1, 1.5], [7.0, 8.2]]))  # [0 1]
```

### K-Means

<img src="docs/assets/clusters.svg" width="100%" alt="Five starbursts in shades of blue, each point joined to its white cluster centre.">

<sub>Every point is tied to its nearest centre. K-Means looks for centres that keep those lines short.</sub>

> *Where are the groups, when nobody has labelled them?*

$$\min_{\mu} \sum_i \min_j \lVert x_i - \mu_j \rVert^2$$

```python
from axiomml.machine_learning.clustering import kmeans

X = [[1.0, 2.0], [1.5, 1.8], [8.0, 8.5], [9.0, 9.0]]

centroids, labels, inertia = kmeans(X, k=2, random_state=42)
print(labels)  # the first two points share a label, and so do the last two
```

## Get started

You need Python 3.11 or newer.

```bash
git clone https://github.com/PiyushKumar74110/AxiomML.git
cd AxiomML
python -m venv .venv
source .venv/bin/activate    # Windows: .venv\Scripts\activate
python -m pip install -e .

python examples/kmeans_example.py
```

There are more scripts to run in [`examples/`](examples/README.md).

## The map

Solid blue boxes have working code. Dashed black boxes are empty packages waiting for
someone to write them.

```mermaid
flowchart LR
    F([Foundations]) --> LA[Linear algebra]
    F --> CA[Calculus]
    F --> PR[Probability]
    F --> IT[Information theory]

    M([Machine learning]) --> CL[Classification]
    M --> KM[Clustering]
    M --> RE[Regression]
    M --> LO[Loss functions]

    O([Optimization]) --> GD[Gradient descent]

    D([Deep learning]) --> NN[Neural networks]
    D --> BP[Backpropagation]
    D --> AT[Attention]

    classDef done fill:#1552c8,stroke:#2f7bff,color:#ffffff
    classDef open fill:#05070d,stroke:#2f7bff,color:#8fd0ff,stroke-dasharray:5 4
    classDef area fill:#05070d,stroke:#8fd0ff,color:#f2f8ff
    class LA,CA,CL,KM done
    class F,M,O,D area
    class PR,IT,RE,LO,GD,NN,BP,AT open
```

| Working today | Import from |
| --- | --- |
| Vector arithmetic | `axiomml.foundations.linear_algebra.vectors` |
| Matrix arithmetic | `axiomml.foundations.linear_algebra.matrix` |
| Finite differences and gradients | `axiomml.foundations.calculus.derivatives` |
| Decision tree classifier (Gini or entropy) | `axiomml.machine_learning.classification` |
| K-Means | `axiomml.machine_learning.clustering` |

AxiomML is for learning, not production, and is under active development.

<details>
<summary><b>Where things live in the repository</b></summary>

```text
AxiomML/
├── src/axiomml/    the library, organized by topic
├── tests/          tests, mirroring the library
├── examples/       scripts you can run
├── docs/           explanations and derivations
└── research/       papers, ideas and experiments
```

</details>

## Contributing

**Pick a dashed box and make it solid.** A good contribution explains the
mathematics, implements it readably, tests it and, where practical, includes an
example. Start with [CONTRIBUTING.md](CONTRIBUTING.md), then set up the tools:

```bash
python -m pip install -e ".[dev]"
python -m pytest
ruff check .
ruff format .
```

## License

MIT. See [LICENSE](LICENSE).
