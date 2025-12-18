# 🧠 Minesweeper Reinforcement Learning Project

This project trains and evaluates reinforcement learning agents to play Minesweeper.
This project includes a Minesweeper environment (Gymnasium-style) and a Deep Q-Network (DQN) agent with a CNN backbone.
The original project environment can be found here: https://github.com/markov-labs/RL-Minesweeper


## 📐 Project Structure

```
minesweeper-rl/
├── backend/                 # Core game logic, board generation, game state
│   ├── __init__.py
│   ├── board.py             # MinesweeperBoard class: logic, reveal, flag, etc.
│   ├── game.py              # GameSession class: player actions, win/loss, resets
│   └── utils.py             # Helper functions (e.g., random board gen, display)

├── frontend/                # Local web interface (Flask + JS or full SPA)
│   ├── static/              # JS, CSS, images
│   ├── templates/           # HTML templates
│   ├── app.py               # Flask app (serves game + API for model interaction)
│   └── api.py               # Defines REST endpoints (e.g., /new_game, /step, /state)

├── models/                             # Folder for RL agents
│   ├── base_agent.py                   # BaseAgent class (standard API: act(), observe(), train())
│   ├── dqn_agent/                      # DQN + CNN Agent
│   │   ├── dqn_agent.py                # DQNAgent(BaseAgent)
│   │   └── minesweeper_small.yaml      # Custom Configuration
│   ├── dqn_cnn_agent                   # DQN + CNN Agent with Transfer Learning
|   |   ├── dqn_cnn_agent.py            # DQN_CNN_Agent(BaseAgent)
|   |   ├── minesweeper_small.yaml      # Custom Configuration
│   └── registry.py                     # Auto-discovery / loading of available models
│   └── saved_models.py                 # Stores the .pth for models and conv_weights

├── evaluation/              # Code for running and comparing models
│   ├── evaluate.py
│   ├── leaderboard.json     # Optional: shared results
│   └── visualizer.py        # For replay rendering, statistics, heatmaps

├── notebooks/               # Optional: for experimentation, debugging, analysis

├── config/                  # Game or training configs (YAML or JSON)
│   ├── game_config.yaml
│   └── training_config.yaml

├── tests/                   # Unit tests for backend, models
│   └── test_board.py

├── README.md
├── requirements.txt
└── setup.py                 # Optional: make it pip-installable as a package
```

## Installation

```bash
python -m venv .venv
# Windows: 
source venv/scripts/activate
# macOS/Linux
source .venv/bin/activate

pip install -r requirements.txt

```

## Quick Start
Ensure that the path to access each agent is setup correctly. Move the .yaml and .py files directly under models, such that it isn't nested. 

To train the DQNAgent, you can run:

```bash
python -m models.dqn_agent.dqn_agent --episodes 100
```

Similarly, to train the DQN_CNN_Agent, you can run:
```bash
python -m models.dqn_cnn_agent.dqn_cnn_agent --episodes 100
```
Note - for running DQN_CNN_Agent, you will need to uncomment code blocks depending on what board size is being trained.
```bash
        # # 4x4 Board, 3 Mines Training 
        # print("Training 4x4 Board")
        # agent.train_for_episodes(env, num_episodes=args.episodes, save_path=args.save_path)
        # agent.save_conv_layers("models/saved_models/conv_4x4.pth")

        # # 5x5 Board, 4 Mines Training 
        # print("Training 5x5 Board")
        # agent.load_conv_layers(path="models/saved_models/conv_4x4.pth")
        # agent.train_for_episodes(env, num_episodes=args.episodes, save_path=args.save_path)
        # agent.save_conv_layers("models/saved_models/conv_5x5.pth")
        
        # # 6x6 Board, 5 Mines Training 
        print("Training 6x6 Board")
        agent.load_conv_layers(path="models/saved_models/conv_5x5.pth")
        agent.train_for_episodes(env, num_episodes=args.episodes, save_path=args.save_path)
        agent.save_conv_layers("models/saved_models/conv_6x6.pth")
```
This ensures the correct conv_weights.pth is saved and loaded. 

Common outputs:
- A saved model checkpoint (.pth)
- A CSV of training states (loss, reward, epsilon, steps)
- For DQN_CNN with Transfer Learning: convolutional weights are saved and loaded between board size increases. 

## Evaluate a Saved Model
To evaluate a saved model, you can run:
```bash
python -m evaluation.evaluate
```




