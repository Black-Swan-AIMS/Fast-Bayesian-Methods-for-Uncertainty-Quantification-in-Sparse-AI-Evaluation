# Deriving the initial alpha and beta from the implementation

The active predictor does not create variables named `alpha_initial` or `beta_initial`. They are the Beta prior parameters implied by the prediction formula in [`beta_runtime.py`](beta_runtime.py), lines 63–65.

## 1. Read the historical mean

Line 63 selects the saved mean for the model, with a global fallback:

```python
mean = self.prior['model_means'].get(name, self.prior['global_mean'])
```

Write this mean as $\mu$. It represents the prior expected success rate:

$$
\mathbb{E}[\theta] = \mu,
$$

where $\theta$ is the unknown success rate for the current subject configuration and benchmark. The saved means come from [`assets/model_priors.json`](assets/model_priors.json); the code that fitted those means is not included in this package.

## 2. Count the newly observed outcomes

Line 64 filters the labeled records and counts successes:

```python
obs = observations(input, labeled); successes = sum(y for x, y in obs)
```

The `observations()` function keeps only records with the same complete subject configuration and benchmark ID. Matching labels must be binary: 1 for success and 0 for failure.

Define:

$$
s = \texttt{successes}, \qquad
n = \texttt{len(obs)}, \qquad
f = n-s.
$$

Thus, $s$ is the number of successes, $f$ is the number of failures, and $n=s+f$ is the total number of matching observations.

## 3. Write the implemented prediction mathematically

Line 65 returns:

```python
return float((2*mean+successes)/(2+len(obs)))
```

In mathematical notation:

$$
\boxed{\hat p = \frac{2\mu+s}{2+n}}.
$$

To identify the initial alpha and beta, compare this expression with the general Beta–Bernoulli prediction formula.

## 4. Derive the Beta–Bernoulli posterior

Assume the matching outcomes are conditionally independent Bernoulli observations with a shared success rate $\theta$:

$$
y_i\mid\theta \sim \operatorname{Bernoulli}(\theta).
$$

Place a Beta prior on that success rate:

$$
\theta \sim \operatorname{Beta}(\alpha_0,\beta_0).
$$

The prior density is proportional to:

$$
p(\theta) \propto \theta^{\alpha_0-1}(1-\theta)^{\beta_0-1}.
$$

For $s$ successes and $f$ failures, the likelihood is proportional to:

$$
p(\mathbf y\mid\theta) \propto \theta^s(1-\theta)^f.
$$

Bayes' rule multiplies the prior and likelihood. Adding the exponents gives:

$$
\begin{aligned}
p(\theta\mid\mathbf y)
&\propto p(\mathbf y\mid\theta)\,p(\theta) \\
&\propto \theta^{\alpha_0+s-1}(1-\theta)^{\beta_0+f-1}.
\end{aligned}
$$

This is the kernel of another Beta distribution:

$$
\boxed{\theta\mid\mathbf y \sim \operatorname{Beta}(\alpha_0+s,\;\beta_0+f)}.
$$

Therefore, the posterior parameters are:

$$
\alpha = \alpha_0+s, \qquad \beta = \beta_0+f.
$$

## 5. Obtain the predictive probability

For a new Bernoulli outcome, the predictive probability of success is the posterior mean of $\theta$:

$$
\begin{aligned}
P(y_{\mathrm{new}}=1\mid\mathbf y)
&= \int_0^1 \theta\,p(\theta\mid\mathbf y)\,d\theta \\
&= \frac{\alpha}{\alpha+\beta} \\
&= \frac{\alpha_0+s}{\alpha_0+\beta_0+s+f} \\
&= \frac{\alpha_0+s}{\alpha_0+\beta_0+n}.
\end{aligned}
$$

Here we use the fact that the mean of $\operatorname{Beta}(a,b)$ is $a/(a+b)$.

## 6. Recover the initial parameters from line 65

Compare the general prediction formula with the implementation:

$$
\underbrace{\frac{\alpha_0+s}{\alpha_0+\beta_0+n}}_{\text{Beta–Bernoulli prediction}}
=
\underbrace{\frac{2\mu+s}{2+n}}_{\text{implemented prediction}}.
$$

Matching the numerator gives:

$$
\boxed{\alpha_0=2\mu}.
$$

Matching the denominator gives:

$$
\alpha_0+\beta_0=2.
$$

Substitute $\alpha_0=2\mu$ and solve for $\beta_0$:

$$
\boxed{\beta_0=2-2\mu=2(1-\mu)}.
$$

More generally, choosing a prior mean $\mu$ and prior strength $\kappa>0$ gives:

$$
\boxed{\alpha_0=\kappa\mu,\qquad\beta_0=\kappa(1-\mu)}.
$$

These choices satisfy both:

$$
\frac{\alpha_0}{\alpha_0+\beta_0}=\mu,
\qquad
\alpha_0+\beta_0=\kappa.
$$

The active implementation fixes $\kappa=2$.

## 7. Locate the calculation in the code

In line 65, `2*mean` directly evaluates $\alpha_0$. There is no separate calculation or storage of $\beta_0$: the denominator uses the already-known sum $\alpha_0+\beta_0=2$.

The fully expanded equivalent of lines 63–65 is:

```python
mean = self.prior['model_means'].get(name, self.prior['global_mean'])
obs = observations(input, labeled)
successes = sum(y for x, y in obs)
failures = len(obs) - successes

alpha_initial = 2 * mean
beta_initial = 2 * (1 - mean)

alpha_posterior = alpha_initial + successes
beta_posterior = beta_initial + failures

return float(alpha_posterior / (alpha_posterior + beta_posterior))
```

The original code simplifies the denominator:

$$
\begin{aligned}
\alpha+\beta
&= (2\mu+s)+\bigl(2(1-\mu)+f\bigr) \\
&= 2+s+f \\
&= 2+n.
\end{aligned}
$$

This produces the compact expression used on line 65:

```python
return float((2*mean+successes)/(2+len(obs)))
```

Although `model_priors.json` also contains `"strength": 2`, this field is not read by `ModelPrior.predict()`. The strength is hardcoded in line 65, so changing the JSON field alone would not change the prediction.

## 8. Derive the weighting of history and new evidence

For $n>0$, rearrange the prediction:

$$
\begin{aligned}
\hat p
&= \frac{2\mu+s}{2+n} \\
&= \frac{2}{2+n}\mu + \frac{n}{2+n}\frac{s}{n}.
\end{aligned}
$$

Thus:

$$
\boxed{
\hat p
=
\underbrace{\frac{2}{2+n}}_{\text{history weight}}\mu
+
\underbrace{\frac{n}{2+n}}_{\text{new evidence weight}}\frac{s}{n}
}.
$$

The prior carries the weight of two pseudo-observations. This is the chosen strength of the prior, not the number of historical examples used to obtain its mean. Each matching new outcome adds one unit of evidence.

With no new observations, use the original formula directly:

$$
\hat p = \frac{2\mu}{2}=\mu.
$$

## 9. Worked example

The saved mean for `openai gpt-4o mini` is:

$$
\mu=0.5825234195582488.
$$

The implied initial parameters are:

$$
\alpha_0=2\mu\approx1.1650468391,
\qquad
\beta_0=2(1-\mu)\approx0.8349531609.
$$

After three successes and one failure:

$$
\alpha\approx4.1650468391,
\qquad
\beta\approx1.8349531609.
$$

The predictive probability is:

$$
\hat p
=\frac{4.1650468391}{4.1650468391+1.8349531609}
\approx0.6941744732
=69.42\%.
$$

Equivalently, history gets one-third of the weight and the new observed rate gets two-thirds:

$$
\hat p
=\frac{2}{6}(0.5825234196)+\frac{4}{6}\left(\frac{3}{4}\right)
\approx0.6941744732.
$$
