# Demo narration script

## 1. title  (00:00:00)

This is a GPU accelerated Monte Carlo simulation engine, built on JAX, AMD's Lemonade Server, and the ROCm open GPU software stack.

## 2. arch  (00:00:13)

The models are plain Python. JAX traces them, and its jit, vmap and grad transforms hand the program to the XLA compiler, which fuses it into a few kernels for the ROCm and HIP runtime on an AMD GPU. The results go to Lemonade Server, which runs a local language model as an AI risk analyst and the Kokoro voice you are hearing now.

## 3. backend  (00:00:40)

First, the engine checks which device JAX can see. This recording ran on the CPU, because JAX's ROCm build is Linux only. The exact same code runs on the AMD GPU inside the ROCm JAX Docker container or under WSL.

## 4. pi  (00:00:59)

A warm-up. Throw random points at a square and count how many land inside the quarter circle. Streaming 16.8 million samples through batched scans gives pi to within 1.3e-04.

## 5. paths  (00:01:15)

Now finance. Each line is one simulated stock price, following geometric Brownian motion with twenty percent volatility over 252 trading days. On the right is the terminal price distribution from four hundred thousand paths.

## 6. convergence  (00:01:34)

Pricing a European call with antithetic variates, the Monte Carlo estimate converges onto the Black-Scholes value as paths increase. With 16.8 million paths the price is 7.134 against an exact 7.128, within 2.3 standard errors.

## 7. greeks  (00:01:56)

Because the whole simulation is differentiable, jax dot grad gives the Greeks directly. Delta, vega and rho all match the analytic values to within 0.05%, with no bump and reprice.

## 8. var  (00:02:12)

For risk, four correlated assets are simulated together using a Cholesky factor. Over a ten day horizon, the ninety-nine percent value at risk is about 400 thousand dollars, and the expected shortfall beyond it is 458 thousand. The same engine prices a path-dependent Asian option at 3.16.

## 9. bench  (00:02:37)

Speed. Against vectorised NumPy on the same hardware, the compiled JAX kernel processes 402 million paths per second, 7.2 times faster at 67.1 million paths. On a ROCm GPU, that gap widens further.

## 10. analyst  (00:02:57)

The European call price is $7.13, matching Black-Scholes ($7.13) within 0.57% error. Greeks align closely—delta, vega, rho—showing Monte Carlo accuracy. Portfolio VaR at 99% is $400K, CVaR $457K, indicating high tail risk. JAX outperforms NumPy by 7x in speed. Practical takeaway: use JAX for faster, scalable simulations without sacrificing accuracy.

## 11. outro  (00:03:34)

One Python codebase, compiled by JAX for AMD GPUs, explained and narrated locally by Lemonade. Everything you saw is reproducible from the repository.
