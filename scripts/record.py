"""
Record a trained agent in action using Gymnasium RecordVideo; saves to videos/.
"""


# TODO: implement recording
#   - args: --algo, --env, --model_path
#   - make_env(..., record=True, video_folder=VIDEOS_DIR, name_prefix=f"{algo}-{env}")
#   - load trained agent, play 1-3 episodes greedily (argmax action), close env to save the video
#   - record the best model for every algo/env (A2C, PPO, SAC x 3 envs)
#   - add a "Record video" cell in notebooks/colab_train.ipynb
