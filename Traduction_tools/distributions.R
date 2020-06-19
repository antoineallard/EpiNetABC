# Title     : TODO
# Objective : TODO
# Created by: bastian
# Created on: 2020-06-17

cases = 100000
it_k = 0.5
it_R0 = 2

prob_p = it_k / (it_R0 + it_k)  # Probability p
# Negative binomial distribution
secondary = rnbinom(n=cases, size=it_k, prob=prob_p)

png(file="R_negbinom_distribution.png",
width=600, height=350)
hist(secondary, col = "steelblue",
     breaks = max(secondary), main = sprintf("Negative binomial from R \n Cases = %s, k = %s, R0 = %s",
  cases, it_k, it_R0))
dev.off()

# Gamma distribution
gamma_shape = 2
it_sigma = 5

times = rgamma(cases, shape = gamma_shape, rate = gamma_shape/it_sigma)
png(file="R_gamma_distribution.png",
width=600, height=350)
hist(times, col = "steelblue",
     breaks = max(times), main = sprintf("Gamma distribution from R \n Cases = %s, Gamma shape = %s, sigma = %s",
  cases, gamma_shape, it_sigma))
dev.off()

