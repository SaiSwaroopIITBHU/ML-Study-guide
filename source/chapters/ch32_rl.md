---
title: Reinforcement Learning
short: Reinforcement Learning
subtitle: Learning from rewards, one decision at a time
quip: "Nobody gives me labels in reinforcement learning. I just try things, and occasionally someone gives me a cookie. Mostly I walk into walls. It's very character-building."
learn: Formalise sequential decision problems as Markov decision processes (states, actions, transitions, rewards, discount) | Define policies and value functions, and write the Bellman equations | Solve known MDPs with value iteration and policy iteration | Learn without a model using Q-learning and the exploration–exploitation trade-off | Scale up with deep Q-networks, policy gradients, actor–critic methods and PPO | Connect RL to continuous control (LQR) and to RLHF for language models
mood: happy
---

## Learning from rewards

In supervised learning someone tells the model the right answer for every example. In many problems nobody can: what is the "correct" move in a game of Go, or the correct motor command for a walking robot at this instant? What we *can* provide is a **reward** signal that says how well things went, often long after the decisive actions. **Reinforcement learning (RL)** learns behaviour from such rewards by trial and error.

@fig f32_loop | The reinforcement-learning loop.

RL has produced some of AI's most famous results (TD-Gammon in backgammon, Atari games from pixels with DQN, AlphaGo and AlphaZero), and it controls robots, data-centre cooling and recommendation strategies. For this book's story, its most important modern use is **RLHF**, which turned pretrained language models into helpful assistants (Chapter 30), and the RL training of "reasoning" models.

## Markov decision processes

CS229 formalises the problem as a **Markov decision process (MDP)**, a tuple $(S, A, \{P_{sa}\}, \gamma, R)$:

- $S$: the set of **states** (positions on a board, a robot's joint angles).
- $A$: the set of **actions**.
- $P_{sa}$: the **transition probabilities**: taking action $a$ in state $s$ leads to state $s'$ with probability $P_{sa}(s')$.
- $\gamma\in[0,1)$: the **discount factor**.
- $R$: the **reward function**, $R(s)$ or $R(s,a)$.

The **Markov property** says the future depends only on the current state and action, not on how you got there. The agent's goal is to choose actions maximising the expected **discounted return**:

$$\mathbb{E}\left[R(s_0) + \gamma R(s_1) + \gamma^2R(s_2) + \cdots\right].$$

Discounting makes the sum finite, expresses a preference for rewards sooner rather than later (money now is worth more than money later), and accounts for uncertainty about the far future. With $\gamma = 0.99$, a reward 100 steps ahead is worth about 37% of an immediate one.

@fig f32_discount | How much future rewards count for different discount factors.

!!! example "CS229's grid world"
    A robot lives in a 4×3 grid with one wall. Two squares are terminal: +1 (goal) and −1 (pit). Actions are N, S, E, W, but the robot is unreliable: it moves in the intended direction with probability 0.8 and slips sideways with probability 0.1 each way (bumping into walls leaves it in place). Every non-terminal step costs a little (reward −0.02), encouraging it to finish.

@fig f32_grid | The grid world MDP and its noisy dynamics.

## Policies and value functions

A **policy** $\pi$ maps states to actions (or to probabilities of actions, $\pi(a\mid s)$). The **value function** of a policy is the expected return when starting in $s$ and following $\pi$:

$$V^\pi(s) = \mathbb{E}\left[R(s_0)+\gamma R(s_1)+\gamma^2R(s_2)+\cdots\;\middle|\;s_0 = s,\pi\right].$$

It satisfies the **Bellman equation**: the value of a state is the immediate reward plus the discounted expected value of the next state,

$$V^\pi(s) = R(s) + \gamma\sum_{s'}P_{s\pi(s)}(s')\,V^\pi(s').$$

For a fixed policy and finite MDP, that's a system of $|S|$ linear equations, which you can solve directly.

The **optimal value function** $V^*(s) = \max_\pi V^\pi(s)$ satisfies the **Bellman optimality equation**:

$$V^*(s) = R(s) + \max_{a\in A}\gamma\sum_{s'}P_{sa}(s')\,V^*(s'),$$

and the optimal policy acts greedily with respect to it: $\pi^*(s) = \arg\max_a\sum_{s'}P_{sa}(s')V^*(s')$. Remarkably, one policy is optimal for *every* starting state.

@fig f32_bellman | The Bellman backup: a state's value comes from the best action's expected next-state values.

It's often more convenient to use the **action-value** (Q) function, the expected return after taking action $a$ in state $s$ and acting optimally afterwards:

$$Q^*(s,a) = R(s) + \gamma\sum_{s'}P_{sa}(s')\max_{a'}Q^*(s',a').$$

With $Q^*$ you can act optimally without knowing the transition probabilities: just pick $\arg\max_aQ^*(s,a)$.

## Solving known MDPs: value and policy iteration

When the MDP (transitions and rewards) is known, dynamic programming finds the optimal policy.

**Value iteration:**

1. Initialise $V(s) = 0$ for all $s$.
2. Repeat until convergence: for every state, $V(s) \leftarrow R(s) + \max_a\gamma\sum_{s'}P_{sa}(s')V(s')$.

Each sweep applies the Bellman optimality equation as an update. Because it's a contraction (with $\gamma<1$), $V$ converges to $V^*$.

@fig f32_value_iter | Value iteration on the grid world. Values spread outwards from the terminal squares with each sweep.

**Policy iteration:**

1. Initialise $\pi$ randomly.
2. Repeat: (a) **policy evaluation:** solve the linear Bellman equations for $V^\pi$; (b) **policy improvement:** set $\pi(s)\leftarrow\arg\max_a\sum_{s'}P_{sa}(s')V^\pi(s')$.
3. Stop when the policy no longer changes.

Policy iteration converges in few iterations but each is expensive for large state spaces (a linear solve); value iteration does cheap sweeps. Both are used.

@fig f32_policy | Optimal policies for two step costs. With a small cost the robot takes the long safe route; with a large cost it risks the pit to finish quickly.

### Learning a model

If you don't know $P_{sa}$, you can **estimate** it from experience: run the agent, count transitions, and set $\hat{P}_{sa}(s') = \frac{\#(s\xrightarrow{a}s')}{\#(s,a)}$ (and average observed rewards). Then plan with value iteration on the estimated model, act, collect more data, and repeat. This is **model-based RL**.

## Model-free learning: Q-learning

Often building a model is impractical. **Model-free** methods learn values or policies directly from experienced transitions $(s, a, r, s')$.

**Q-learning** (Watkins, 1989) keeps an estimate $Q(s,a)$ and, after each transition, nudges it towards a **temporal-difference (TD) target**:

$$Q(s,a)\leftarrow Q(s,a) + \alpha\left[r + \gamma\max_{a'}Q(s',a') - Q(s,a)\right].$$

The bracket is the **TD error**: the difference between a better-informed estimate (actual reward plus the estimated value of where you landed) and the old estimate. Q-learning is **off-policy**: it learns about the optimal (greedy) policy even while behaving differently, for example while exploring. Its on-policy cousin **SARSA** uses the action actually taken next instead of the max.

@fig f32_qlearning | Q-learning on the grid world: returns improve as the agent learns from its own experience.

### Exploration vs exploitation

To learn, the agent must try actions it doesn't yet think are best (**explore**); to earn reward, it should use what it knows (**exploit**). The simplest balance is **ε-greedy**: with probability ε take a random action, otherwise the greedy one, typically decaying ε over time. Alternatives include optimistic initial values, upper confidence bounds (UCB) and Thompson sampling. The pure form of the dilemma is the **multi-armed bandit**: several slot machines with unknown payout rates; which do you play?

@fig f32_bandit | On a 5-armed bandit, never exploring (ε = 0) locks onto a mediocre arm; a little exploration finds the best one.

## Scaling up: function approximation

Tables of $Q(s,a)$ only work for small, discrete state spaces. A robot's or a game's states are continuous or astronomically many, so we **approximate** values or policies with parameterised functions, typically neural networks.

### Continuous states and fitted value iteration

CS229 discusses **discretisation** (coarse grids, which suffer from the curse of dimensionality) and **fitted value iteration**: sample states, compute Bellman targets using a simulator, and fit a regression model $V(s)\approx\boldsymbol\theta^\top\phi(s)$ to them, repeating. For systems with linear dynamics and quadratic costs, the **Linear Quadratic Regulator (LQR)** gives the optimal controller in closed form (a linear feedback law found by solving a Riccati equation), and it's widely used in robotics and control, including locally around non-linear trajectories.

### Deep Q-networks

**DQN** (DeepMind, 2013–2015) learned to play dozens of Atari games from raw pixels at human level with a CNN estimating $Q(s,\cdot)$ for all actions. Two tricks stabilised training:

- **Experience replay:** store transitions in a buffer and train on random minibatches, breaking the correlation between consecutive samples.
- **Target network:** compute TD targets with a slowly updated copy of the network, so the target doesn't chase itself.

Improvements followed: Double DQN (reduces overestimation), dueling networks, prioritised replay, and the combined "Rainbow".

@fig f32_dqn | The DQN training setup.

```python
import gymnasium as gym, torch, torch.nn as nn, random, copy, numpy as np
env = gym.make("CartPole-v1")
q_net = nn.Sequential(nn.Linear(4, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 2))
target = copy.deepcopy(q_net)                      # separate target network
opt = torch.optim.Adam(q_net.parameters(), lr=1e-3); buffer, gamma, eps = [], 0.99, 1.0

for episode in range(500):
    s, _ = env.reset(); done = False
    while not done:
        a = env.action_space.sample() if random.random() < eps else q_net(torch.tensor(s)).argmax().item()
        s2, r, term, trunc, _ = env.step(a); done = term or trunc
        buffer.append((s, a, r, s2, term)); s = s2
        if len(buffer) > 1000:
            S, A, R, S2, T = map(np.array, zip(*random.sample(buffer, 64)))
            q = q_net(torch.tensor(S, dtype=torch.float32)).gather(1, torch.tensor(A)[:, None]).squeeze()
            with torch.no_grad():
                y = torch.tensor(R, dtype=torch.float32) + gamma * target(torch.tensor(S2, dtype=torch.float32)).max(1).values * (1 - torch.tensor(T, dtype=torch.float32))
            loss = nn.functional.smooth_l1_loss(q, y); opt.zero_grad(); loss.backward(); opt.step()
    eps = max(0.05, eps * 0.99)
    if episode % 10 == 0: target.load_state_dict(q_net.state_dict())
```

### Policy gradients

Instead of learning values and acting greedily, **policy-gradient** methods parameterise the policy directly, $\pi_\theta(a\mid s)$ (e.g. a network with a softmax over actions), and adjust θ by gradient ascent on the expected return. The **REINFORCE** estimator (Williams, 1992; derived in CS229) is

$$\nabla_\theta J(\theta) = \mathbb{E}\left[\sum_t\nabla_\theta\log\pi_\theta(a_t\mid s_t)\;G_t\right],$$

where $G_t$ is the return following time $t$. In words: **increase the log-probability of actions in proportion to how good the outcome after them was.** Subtracting a **baseline** (such as the average return, or a learned value $V(s)$) from $G_t$ leaves the gradient unbiased but greatly reduces its variance; $G_t - V(s_t)$ is called the **advantage**.

@fig f32_pg | Policy gradient in a picture: after a good outcome, the actions that produced it become more probable.

Policy methods handle continuous actions naturally (output the mean of a Gaussian over torques) and can learn stochastic policies.

### Actor–critic and PPO

**Actor–critic** methods combine both: an **actor** (the policy) and a **critic** (a value function) that estimates advantages to reduce variance. Large policy updates can wreck performance, so **Proximal Policy Optimisation (PPO)** (Schulman et al., 2017) limits how far each update moves the policy by **clipping** the probability ratio $\rho = \frac{\pi_\theta(a\mid s)}{\pi_{\text{old}}(a\mid s)}$:

$$L^{\text{CLIP}} = \mathbb{E}\left[\min\left(\rho\,\hat{A},\;\text{clip}(\rho,1-\epsilon,1+\epsilon)\,\hat{A}\right)\right].$$

PPO is robust, simple and the default in many domains, including the RLHF stage of training LLMs: the "state" is the prompt plus tokens so far, an "action" is the next token, and the "reward" comes from a reward model at the end of the response, with a KL penalty to the reference model (Chapter 30).

@fig f32_taxonomy | A map of RL methods.

## RL in practice

- **Reward design is hard.** Agents optimise exactly what you reward, which may not be what you meant (**reward hacking**): a boat-racing agent famously learned to circle forever collecting bonus points instead of finishing the race.
- **Sample inefficiency:** RL often needs millions of interactions; simulators, model-based methods and offline RL (learning from logged data) help.
- **Instability and variance:** results vary across random seeds; evaluate over several.
- **Tools:** Gymnasium (environments), Stable-Baselines3 and RLlib (algorithms), TRL (RLHF for language models).

!!! fun "The reward function strikes again"
    Researchers rewarded a simulated robot for moving its body forward fast. It discovered that exploiting a physics glitch to vibrate across the floor upside-down scored better than walking. Technically correct. The best kind of correct. Absolutely not what anyone wanted.

!!! summary
    - RL learns behaviour from **rewards** through interaction; it underlies game-playing AIs, robotics and **RLHF**.
    - An **MDP** has states, actions, transitions, rewards and a discount γ; the goal is maximal expected discounted return.
    - **Value functions** $V^\pi$, $V^*$, $Q^*$ satisfy **Bellman equations**; the optimal policy is greedy with respect to $V^*$ or $Q^*$.
    - With a known model: **value iteration** (repeated Bellman optimality backups) and **policy iteration** (evaluate, improve); or **learn the model** from experience.
    - Model-free: **Q-learning** with TD updates (off-policy), **ε-greedy** exploration; bandits illustrate explore vs exploit.
    - Scale up with **function approximation**: fitted value iteration, **LQR** for linear-quadratic control, **DQN** (replay buffer, target network), **policy gradients** (REINFORCE with baselines/advantages), **actor–critic** and **PPO** (clipped updates; used in RLHF).
    - Beware reward hacking, sample inefficiency and instability.

!!! check
    1. What does the discount factor γ = 0 make the agent care about? <span class="ans">Answer: only the immediate reward.</span>
    2. Write the Q-learning update. <span class="ans">Answer: Q(s,a) ← Q(s,a) + α[r + γ max_a′ Q(s′,a′) − Q(s,a)].</span>
    3. Why is Q-learning called off-policy? <span class="ans">Answer: it learns the value of the greedy (optimal) policy while following a different, exploratory behaviour policy.</span>
    4. What two tricks stabilise DQN? <span class="ans">Answer: experience replay and a target network.</span>
    5. In RLHF, what plays the role of the reward? <span class="ans">Answer: the score from a reward model trained on human preference comparisons (minus a KL penalty).</span>

!!! interview
    - *"Explain the Bellman equation."* Value = immediate reward + discounted expected value of the next state (max over actions for optimality).
    - *"Value iteration vs policy iteration?"* Repeated optimality backups vs alternating exact evaluation and greedy improvement.
    - *"How is RL used to train ChatGPT-style models?"* Reward model from preferences + PPO with KL penalty (or DPO as an RL-free alternative).

!!! source
    Based on Stanford CS229 Lectures 17–20 (Markov decision processes, value and policy iteration, learning a model, continuous state MDPs and fitted value iteration, state-action rewards, finite-horizon MDPs, LQR, debugging RL, policy search and REINFORCE); Géron's published 2nd edition, Chapter 18 (reinforcement learning, policy gradients, Q-learning, DQN variants); and Alammar & Grootendorst Chapter 12 (PPO in RLHF).
