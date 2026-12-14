# Learning RL from the ground up

Goal: be hireable at a frontier RL lab (Google DeepMind and similar).
Method: **concepts and math first**. Most supporting code is provided while you
act as the researcher: predict, interpret, debug, design the next experiment.
The exception is three hand-coded milestones (below), where writing it
yourself is the only way to get the understanding.

Core textbook: Sutton & Barto, *Reinforcement Learning: An Introduction* (2nd ed.),
free at incompleteideas.net/book/the-book-2nd.html. Watch David Silver's UCL RL
lectures (he led AlphaGo at DeepMind) alongside it.

## Phases

| # | Topic | Read | Build (from scratch) | Apply to clash-rl |
|---|---|---|---|---|
| 1 | **Bandits**: explore vs exploit, ε-greedy, UCB, incremental means | S&B ch 2 | 10-armed testbed | Which side of a base to attack from |
| 2 | **MDPs & dynamic programming**: returns, discounting, Bellman equations, policy/value iteration | S&B ch 3–4 | Gridworld solver | — |
| 3 | **Model-free tabular**: Monte Carlo, TD(0), SARSA, Q-learning | S&B ch 5–6 | Q-learning on gridworld / FrozenLake | Tiny discretized clash (1 troop type, 4 sides) |
| 4 | **Function approximation → deep RL**: why tabular breaks, DQN (replay buffer, target network) | S&B ch 9–11, DQN paper (Mnih 2015) | DQN on CartPole | — |
| 5 | **Policy gradients**: REINFORCE, baselines, actor-critic, GAE, PPO | S&B ch 13, PPO paper, Spinning Up | REINFORCE → A2C → PPO | Replace SB3 with *your* PPO and match its curve |
| 6 | **Planning & model-based**: MCTS, AlphaZero, MuZero, Dreamer | AlphaZero, MuZero papers | MCTS on tic-tac-toe → AlphaZero on Connect 4 | MCTS attack planner using the sim as the model |
| 7 | **Research skills**: ablations, seeds and confidence intervals, writing it up, JAX | "Deep RL that Matters" (Henderson 2018) | Reproduce one paper result | Write clash-rl up as a short paper |

Math runs in parallel the whole way: probability and expectation (this matters
most), linear algebra, gradients and the chain rule, basic optimization.

## Hand-coded milestones (written entirely by you)

RL bugs rarely crash. They just make the agent learn slightly worse, so you
have to know what every line should do. These three are where that gets built:

1. **Tabular Q-learning** (phase 3, ~40 lines). Makes the Bellman update concrete.
2. **REINFORCE** (phase 5, ~80 lines). You derive the policy gradient on paper, then
   watch it work (and watch its variance hurt).
3. **PPO on clash-rl** (phase 5, ~300 lines). Match SB3's learning curve. Debugging
   your way there is the single most job-relevant exercise in this curriculum.
   Lab interviews probe exactly this level of detail.

## Rules for yourself

1. For every lesson, do the pen-and-paper exercises. They're the real lesson.
2. Predict the result before running anything. When you're wrong, that's where the learning is.
3. Read every line of provided code until you could explain it to someone else.
4. Every experiment uses multiple seeds and reports a mean ± spread. A single run proves nothing.
5. Keep a log in `learn/NOTES.md`: what you tried, what you expected, what happened.
