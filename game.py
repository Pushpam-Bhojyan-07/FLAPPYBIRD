import gymnasium as gym
import flappy_bird_gymnasium
import pygame


env = gym.make("FlappyBird-v0", render_mode="human")
state, info = env.reset()

pygame.init()
clock = pygame.time.Clock()
running = True
episode_done = False

while running:
    action = 0

    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False
        elif event.type == pygame.KEYDOWN:
            if event.key == pygame.K_SPACE:
                if episode_done:
                    state, info = env.reset()
                    episode_done = False
                else:
                    action = 1  # flap

    if running and not episode_done:
        state, reward, terminated, truncated, info = env.step(action)
        episode_done = terminated or truncated

    env.render()
    clock.tick(30)

env.close()
pygame.quit()
