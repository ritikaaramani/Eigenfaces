# Derivations for Person C

Viva notes for the Jacobi eigenvalue algorithm, Method 3 (snapshot PCA) and the
recognition maths.

**Notation.** The code uses the same letters as the maths:

| Maths | Code | Meaning |
|---|---|---|
| $X$ | `X` | $n \times d$ data, one face per row ($n$ faces, $d$ pixels) |
| $\mu$ | `mu` | mean training face |
| $\tilde{X} = X - \mathbf{1}\mu^T$ | `Xc` | centred data |
| $G = \tilde{X}\tilde{X}^T$ | `G` | $n \times n$ Gram matrix |
| $v_i$, $\sigma_i^2$ | `V[:, i]`, `vals[i]` | eigenvectors and eigenvalues of $G$ |
| $u_i$ | `W[:, i]` | eigenfaces ($d$-dimensional) |
| $\lambda_i = \sigma_i^2/(n-1)$ | `lam[i]` | eigenvalues of the covariance $C$ |
| $z = W^T(x-\mu)$ | `z_train`, `z_test` | $k$-number code of a face |

---

## 1. Problem statement

- **Input:** $n$ training faces, each flattened to $d$ pixel values in $[0, 1]$,
  with a person label. Olivetti: $n = 280$, $d = 64 \cdot 64 = 4096$. LFW: $n = 902$,
  $d = 62 \cdot 47 = 2914$.
- **Quantity estimated:** the top-$k$ eigenvectors of the covariance matrix
  $C = \tilde{X}^T\tilde{X}/(n-1)$, called the **eigenfaces** $W = [u_1 \dots u_k]$
  ($d \times k$), and their eigenvalues $\lambda_i$. These are the $k$ directions
  in pixel space along which faces vary most.
- **Outputs:** eigenfaces $W$; for each face a code $z = W^T(x-\mu)$ of $k$ numbers;
  for each test face a predicted identity.
- **Metric:** 1-nearest-neighbour accuracy = correct / total, averaged over 5
  fixed-seed splits. On LFW we also report balanced accuracy and the majority baseline.

**Syllabus concepts:** eigen-decomposition of symmetric matrices, orthogonal
similarity transforms, the SVD and its link to eigenvalues, condition number,
vector norms and inner products.

---

## 2. Jacobi eigenvalue algorithm (`eigenfaces/jacobi_eig.py`)

**Job:** diagonalise a small symmetric $p \times p$ matrix $T$ (the Rayleigh–Ritz
matrix inside A's subspace iteration): $T = V\Lambda V^T$.

**Concept:** an *orthogonal similarity transform* $T \to J^T T J$ keeps the
eigenvalues. We pick plane rotations $J$ that make $T$ more and more diagonal.

### The rotation

$J$ is the identity except in rows and columns $p, q$:
$J_{pp} = J_{qq} = c$, $J_{pq} = s$, $J_{qp} = -s$, with $c = \cos\theta$,
$s = \sin\theta$. Working out the $(p,q)$ entry of $T' = J^T T J$:

$$T'_{pq} = (c^2 - s^2)\,T_{pq} + cs\,(T_{pp} - T_{qq}).$$

### Why $t^2 + 2\tau t - 1 = 0$

Set $T'_{pq} = 0$, divide by $c^2 T_{pq}$, and write $t = s/c = \tan\theta$:

$$(1 - t^2) + t\,\frac{T_{pp} - T_{qq}}{T_{pq}} = 0.$$

With $\tau = \dfrac{T_{qq} - T_{pp}}{2T_{pq}}$ this is $1 - t^2 - 2\tau t = 0$, i.e.
$$t^2 + 2\tau t - 1 = 0, \qquad t = -\tau \pm \sqrt{1 + \tau^2}.$$

### Why the smaller root

We take
$$t = \frac{\operatorname{sgn}(\tau)}{|\tau| + \sqrt{1+\tau^2}}, \qquad c = \frac{1}{\sqrt{1+t^2}}, \qquad s = tc.$$

- It has $|t| \le 1$, so $|\theta| \le 45°$: the smallest rotation that does the
  job. It disturbs the entries that are already small as little as possible, which
  is what makes the sweeps converge.
- Written this way (rationalised), it never subtracts two nearly equal numbers, so
  no digits are lost to cancellation.
- $\operatorname{sgn}(0)$ must be $+1$. If $T_{pp} = T_{qq}$ then $\tau = 0$ and we
  need $t = 1$ (45°). `np.sign(0) = 0` would give $t = 0$, no rotation at all, and the
  entry never gets zeroed. Hence `1.0 if tau >= 0 else -1.0`.

### Why $\operatorname{off}(J^TTJ)^2 = \operatorname{off}(T)^2 - 2T_{pq}^2$

Let $\operatorname{off}(T)^2 = \sum_{i \ne j} T_{ij}^2$.

1. $\|J^TTJ\|_F = \|T\|_F$, because orthogonal transforms keep the Frobenius norm.
2. Only rows and columns $p, q$ change. For $r \ne p, q$, the pair
   $(T_{rp}, T_{rq})$ is rotated by $\theta$, so $T'^2_{rp} + T'^2_{rq} = T^2_{rp} + T^2_{rq}$.
   The off-diagonal mass outside the $2 \times 2$ block is unchanged.
3. Inside the $2 \times 2$ block, the Frobenius norm is also kept:
   $T'^2_{pp} + T'^2_{qq} + 2T'^2_{pq} = T^2_{pp} + T^2_{qq} + 2T^2_{pq}$. Since
   $T'_{pq} = 0$, the diagonal gains exactly $2T_{pq}^2$.

The total is fixed and the diagonal gains $2T_{pq}^2$, so the off-diagonal part
loses $2T_{pq}^2$. Every rotation strictly lowers $\operatorname{off}(T)$.
Convergence is quadratic near the end, usually 5–10 sweeps.

### Stopping rule and output

- Stop when $\operatorname{off}(T) < \text{tol}\cdot\|T\|_F$, with
  `tol = 1e-12`, raised to machine $\varepsilon$ if smaller: no precision can go
  below its own rounding error.
- Skip a pair if $|T_{pq}| \le \varepsilon\|T\|_F$. It is already at rounding level.
- At the end, $V^T T_0 V = \Lambda$ (diagonal), so $T_0 = V\Lambda V^T$. The
  eigenvalues are $\operatorname{diag}(T)$, the eigenvectors are the columns of
  $V$ (which collects all the rotations $V \leftarrow VJ$), sorted largest first.

**Cost:** one rotation changes 2 rows and 2 columns of $T$ and 2 columns of $V$,
which is $O(p)$. A sweep has $p(p-1)/2$ pairs, so it costs $O(p^3)$.
**Memory:** $O(p^2)$ for $T$ and $V$.

---

## 3. Method 3: snapshot PCA (`eigenfaces/snapshot.py`)

**Idea:** when $d \gg n$, solve a small $n \times n$ problem instead of the
huge $d \times d$ one ($280 \times 280$ instead of $4096 \times 4096$).

### Why it works

Form $G = \tilde{X}\tilde{X}^T$ ($n \times n$). If $Gv = \sigma^2 v$, multiply
on the left by $\tilde{X}^T$:
$$\tilde{X}^T\tilde{X}\,(\tilde{X}^Tv) = \tilde{X}^T(\tilde{X}\tilde{X}^Tv) = \sigma^2\,(\tilde{X}^Tv).$$
So $\tilde{X}^Tv$ is an eigenvector of $\tilde{X}^T\tilde{X} = (n-1)C$ with the **same**
eigenvalue $\sigma^2$.

**Length:** with $\|v\| = 1$,
$\|\tilde{X}^Tv\|^2 = v^T\tilde{X}\tilde{X}^Tv = v^TGv = \sigma^2$. So the unit eigenface is
$$u_i = \frac{\tilde{X}^Tv_i}{\sigma_i}, \qquad \lambda_i = \frac{\sigma_i^2}{n-1}.$$

**SVD link:** if $\tilde{X} = V\Sigma U^T$, then $G = V\Sigma^2V^T$ and
$\tilde{X}^T\tilde{X} = U\Sigma^2U^T$. The $v_i$ are left singular vectors, the $u_i$
right singular vectors, and the $\sigma_i$ singular values.

**Rank $\le n-1$:** the centred rows sum to zero ($\sum_j (x_j - \mu) = 0$), which is one
linear dependency among the $n$ rows. So at most $n-1$ of the $\sigma_i$ are non-zero,
and the code caps $k$ at $n-1$.

### Why $1/\sigma_i$ amplifies error

In floating point we get the eigenvectors of $G + E$, where the rounding error is
$\|E\| \approx \varepsilon\,\|G\| = \varepsilon\,\sigma_1^2$. The computed $v_i$ satisfy
$(G+E)v_i = \sigma_i^2 v_i$, so
$v_i^TGv_j = \sigma_i^2\delta_{ij} - v_i^TEv_j$. Therefore
$$u_i^Tu_j = \frac{v_i^T G v_j}{\sigma_i\sigma_j} = \delta_{ij} - \frac{v_i^TEv_j}{\sigma_i\sigma_j},
\qquad |u_i^Tu_j - \delta_{ij}| \lesssim \frac{\varepsilon\,\sigma_1^2}{\sigma_i\sigma_j}.$$
For $j$ near $i$ this is about $\varepsilon\,(\sigma_1/\sigma_i)^2$. The leading
eigenfaces are fine, and the trailing ones lose orthogonality.

The same fact in terms of the **condition number**:
$\kappa(G) = \sigma_1^2/\sigma_n^2 = \kappa(\tilde{X})^2$. Forming $G$ squares it.
Any $\sigma_i < \sqrt{\varepsilon}\,\sigma_1$ has $\sigma_i^2$ below $G$'s rounding
error, so it is pure noise and dividing by it would blow the noise up. The code
drops those components.

We **do not** re-orthonormalise $W$. That would hide exactly the effect that
`experiments/amplification.py` measures. Measured worst error (quick run, NOT FINAL):
Olivetti float64 $8.3\times10^{-14}$, below the bound $1.7\times10^{-12}$; the
synthetic matrix with $\sigma_1/\sigma_i = 10^7$ reaches $1.8\times10^{-3}$.

### Cost

| Step | Time | Memory |
|---|---|---|
| centre | $O(nd)$ | $O(nd)$ |
| $G = \tilde{X}\tilde{X}^T$ | $O(n^2d)$ | $O(n^2)$ |
| shared eigensolver on $G$ | $O(n^2k)$ per iteration | $O(nk)$ |
| back-projection $\tilde{X}^TV/\sigma$ | $O(ndk)$ | $O(dk)$ |
| **total** | $O(n^2d) + O(n^2k)$/iter $+ O(ndk)$ | $O(n^2 + nd)$ |

Compare Method 1: $C$ is $d \times d$, so $O(nd^2)$ time and $O(d^2)$ memory.

Method 3 finds the top-$k$ eigenvectors $v_i$ of $\tilde{X}\tilde{X}^T$ and maps them back to image space via $u_i = \tilde{X}^T v_i / \sigma_i$.

---

## 4. Recognition (`eigenfaces/recognition.py`)

### Projection
$$z = W^T(x - \mu) \in \mathbb{R}^k.$$
Since $W^TW = I$, $WW^T$ is the orthogonal projection onto the face space, and $z$
holds the coordinates of the closest face-space point to $x - \mu$. The training
codes have covariance $\frac{1}{n-1}\sum z z^T = W^TCW = \operatorname{diag}(\lambda)$:
coordinate $i$ has variance $\lambda_i$. Cost: $O(dk)$ per face.

### The three distances

| Metric | Formula | Meaning |
|---|---|---|
| Euclidean | $\|z_a - z_b\|$ | equals the distance between the projected faces in pixel space, because $W^TW=I$ |
| Cosine | $1 - \dfrac{z_a^Tz_b}{\|z_a\|\|z_b\|}$ | angle only, ignores length (overall contrast). A zero code gets distance 1, not $0/0$ |
| Whitened | $\sqrt{\sum_i (z_{a,i} - z_{b,i})^2/\lambda_i}$ | Mahalanobis distance $\sqrt{(z_a-z_b)^T\Lambda^{-1}(z_a-z_b)}$ in eigenspace: every eigenface counts equally |

### The vectorised trick

$$\|a - b\|^2 = \|a\|^2 + \|b\|^2 - 2a^Tb.$$
For all pairs of rows of $A$ ($m \times k$) and $B$ ($N \times k$), this is a column
of $\|a\|^2$ plus a row of $\|b\|^2$ minus $2AB^T$: one matrix product instead of a
double loop. Rounding can give a tiny negative, so we clip at 0 before $\sqrt{\ }$.
Cost $O(mNk)$, memory $O(mN)$.

### 1-NN and accuracy

- Predicted identity: $\hat{y} = y_{j^*}$ with $j^* = \arg\min_j \operatorname{dist}(z, z_j)$
  over the training (gallery) codes. Cost $O(N_\text{gallery}\,k)$ per query.
- Accuracy $= \#\text{correct}/\#\text{test}$. Balanced accuracy = the mean of each
  person's own accuracy. Always guessing one person gives $1/7 \approx 14\%$ balanced
  accuracy on LFW, even though plain accuracy would be 41%.
- Each method is fitted once at the largest $k$. The eigenfaces are sorted, so for
  smaller $k$ we take the first $k$ columns.

---

## 5. Robustness: what to expect, and why

Training images stay clean; only test images are damaged (`experiments/robustness.py`).

- **Noise: PCA denoises.** Independent pixel noise $e$ with variance $s^2$ has
  $E\|e\|^2 = ds^2$, but its projection keeps only $E\|W^Te\|^2 = ks^2$, a fraction
  $k/d = 50/4096 \approx 1.2\%$. Accuracy barely moves up to $s = 0.2$.
- **Occlusion: hurts badly.** Eigenfaces are *global*: every $u_i$ has weight
  all over the image. A black block $\delta$ changes **every** coefficient
  $z_i = u_i^T(x - \mu)$ by $u_i^T\delta$, so the whole code moves. On Olivetti,
  covering 20% drops accuracy from about 92% to about 17% (Euclidean).
- **Lighting: whitening helps.** A smooth light gradient is the kind of large,
  smooth change that the top, high-variance eigenfaces capture. It mostly shifts the
  coordinates with large $\lambda_i$, and whitening divides those by a large
  $\sqrt{\lambda_i}$. Olivetti at strength 1.0: whitened 45.8% vs Euclidean 7.5%
  (quick run, NOT FINAL).

---

## 6. Likely viva questions

**Why does snapshot PCA give the same eigenfaces as covariance PCA?**
If $\tilde{X}\tilde{X}^Tv = \sigma^2v$, then $\tilde{X}^T\tilde{X}(\tilde{X}^Tv) = \sigma^2(\tilde{X}^Tv)$. The vector
is a covariance eigenvector with the same eigenvalue. Divide by
$\|\tilde{X}^Tv\| = \sigma$ to make it unit length.

**When is Method 3 the best choice?**
When $n \ll d$, as with faces: the eigenproblem is $n \times n$, not $d \times d$. Time
$O(n^2d)$ and memory $O(n^2 + nd)$ instead of $O(nd^2)$ and $O(d^2)$.

**What is its weakness?**
Forming $G$ squares the condition number, and dividing by small $\sigma_i$
amplifies rounding error by about $(\sigma_1/\sigma_i)^2$. Trailing eigenfaces lose
orthogonality. Method 2 (direct SVD) avoids this.

**Why not re-orthonormalise $W$?**
Because then we couldn't measure the $1/\sigma$ effect. On real faces it is tiny
anyway ($< 10^{-12}$ in float64).

**Why the smaller root in Jacobi?**
$|\theta| \le 45°$ is the gentlest rotation, which convergence needs, and the
rationalised formula avoids cancellation.

**Why not `np.sign`?**
`np.sign(0) = 0`. Equal diagonal entries give $\tau = 0$, so $t = 0$: no rotation
where 45° is needed, and $T_{pq}$ is never zeroed.

**Why does each Jacobi rotation make progress?**
$\|T\|_F$ is unchanged, and the diagonal gains $2T_{pq}^2$, so
$\operatorname{off}(T)^2$ drops by $2T_{pq}^2$.

**Why centre with training faces only?**
Using test faces in $\mu$ would leak information about the test set into the model.

**Why is $k$ at most $n-1$?**
The centred rows sum to zero, so $\operatorname{rank}(\tilde{X}) \le n-1$.

**Why does Method 3 call A's solver rather than its own?**
So that Methods 1 and 3 use identical code, and a timing difference comes from
matrix size ($d \times d$ vs $n \times n$), not from code quality.

**What is the whitened distance?**
Divide coordinate $i$ by $\sqrt{\lambda_i}$, then use Euclidean distance. It is the
Mahalanobis distance in face space, where every eigenface counts equally.

**Why report balanced accuracy on LFW?**
One person is 41% of LFW, so always guessing him already scores 41%. Balanced
accuracy gives each person equal weight.

**Why is the headline at $k = 50$ rather than the best $k$?**
$k$ was fixed before looking at the results. Choosing the best $k$ from test
accuracy would be tuning on the test set.
