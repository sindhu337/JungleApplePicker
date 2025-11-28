import pygame
import random
import sys
import os
from ml_analysis import gather_apple_image_paths, get_classifier, classify_surface


def load_image(name, scale=None):
    path = os.path.join('assets', name)
    try:
        img = pygame.image.load(path).convert_alpha()
        if scale:
            img = pygame.transform.smoothscale(img, scale)
        return img
    except (FileNotFoundError, pygame.error):
        return None


def load_random_apple_asset(scale):
    good_dir = os.path.join('assets', 'good-apples')
    bad_dir = os.path.join('assets', 'bad-apples')
    good_files = [f for f in os.listdir(good_dir) if f.lower().endswith(
        ('.png', '.jpg', '.jpeg'))] if os.path.isdir(good_dir) else []
    bad_files = [f for f in os.listdir(bad_dir) if f.lower().endswith(
        ('.png', '.jpg', '.jpeg'))] if os.path.isdir(bad_dir) else []
    choices = []
    for f in good_files:
        choices.append((os.path.join(good_dir, f), True))
    for f in bad_files:
        choices.append((os.path.join(bad_dir, f), False))
    if not choices:
        return None, True
    path, is_good = random.choice(choices)
    try:
        img = pygame.image.load(path).convert_alpha()
        img = pygame.transform.smoothscale(img, scale)
        return img, is_good
    except (FileNotFoundError, pygame.error):
        return None, True


# Constants
SCREEN_WIDTH = 1400
SCREEN_HEIGHT = 800
FPS = 60
GROUND_HEIGHT = 0
GROUND_GAP = 5
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
JUNGLE_GREEN = (34, 139, 34)
SKY_BLUE = (135, 206, 235)
BROWN = (139, 69, 19)
RED = (255, 0, 0)
GREEN = (0, 200, 0)


class Player(pygame.sprite.Sprite):
    def __init__(self):
        super().__init__()
        scale_w = max(140, SCREEN_WIDTH // 10)
        scale_h = int(scale_w * 1.5)
        img = load_image('boy.png', (scale_w, scale_h))
        if img:
            self.image_right = img
            self.image_left = pygame.transform.flip(img, True, False)
            self.image = self.image_right
            self.rect = self.image.get_rect()
            self.has_image = True
        else:
            self.image = pygame.Surface((scale_w, scale_h))
            self.image.fill(BLACK)
            self.rect = self.image.get_rect()
            self.has_image = False
        self.rect.centerx = SCREEN_WIDTH // 2

        self.rect.bottom = SCREEN_HEIGHT - GROUND_HEIGHT - GROUND_GAP
        self.speed = max(8, SCREEN_WIDTH // 180)
        self.facing_right = True

    def update(self):
        keys = pygame.key.get_pressed()
        if keys[pygame.K_LEFT]:
            self.rect.x -= self.speed
            self.facing_right = False
            if self.has_image:
                self.image = self.image_left
        if keys[pygame.K_RIGHT]:
            self.rect.x += self.speed
            self.facing_right = True
            if self.has_image:
                self.image = self.image_right
        if self.rect.left < 0:
            self.rect.left = 0
        if self.rect.right > SCREEN_WIDTH:
            self.rect.right = SCREEN_WIDTH


class Apple(pygame.sprite.Sprite):
    def __init__(self, asset_paths):
        super().__init__()
        size = max(70, SCREEN_WIDTH // 20)
        # Just load a random image; classification will happen on collection
        surf = None
        chosen_path = None
        if asset_paths:
            chosen_path = random.choice(asset_paths)
            try:
                surf = pygame.image.load(chosen_path).convert_alpha()
                surf = pygame.transform.smoothscale(surf, (size, size))
            except Exception:
                surf = None
        if surf:
            self.image = surf
        else:
            self.image = pygame.Surface((size, size), pygame.SRCALPHA)
            pygame.draw.circle(
                self.image, RED, (size//2, size//2), size//2 - 2)
        self.rect = self.image.get_rect()
        self.rect.x = random.randrange(50, SCREEN_WIDTH - 50)
        self.rect.y = random.randrange(-500, -100)
        self.fall_delay = random.randint(40, 120)
        self.speedy = random.randrange(3, 6)
        self.on_ground = False
        self.ground_timer = 300
        # Deferred classification attributes
        self.predicted = False
        self.is_good = None
        self.confidence = 0.0
        self.source_path = chosen_path

    def update(self):

        ground_level = SCREEN_HEIGHT - GROUND_HEIGHT - GROUND_GAP - 20
        if self.fall_delay > 0:
            self.fall_delay -= 1
            return
        if not self.on_ground:
            self.rect.y += self.speedy
            if self.rect.bottom >= ground_level:
                self.rect.bottom = ground_level
                self.on_ground = True
        else:
            self.ground_timer -= 1
            if self.ground_timer <= 0:
                self.kill()
            if self.ground_timer < 100 and self.ground_timer % 14 < 7:
                self.image.set_alpha(110)
            else:
                self.image.set_alpha(255)


def main():
    pygame.init()

    try:
        pygame.mixer.init()
    except pygame.error:
        pass

    global SCREEN_WIDTH, SCREEN_HEIGHT

    screen = pygame.display.set_mode(
        (SCREEN_WIDTH, SCREEN_HEIGHT), pygame.RESIZABLE)
    pygame.display.set_caption("Jungle Apple Picker")
    clock = pygame.time.Clock()

    font = pygame.font.Font(None, max(24, SCREEN_WIDTH // 40))

    bg_original = load_image('jungle_bg.png')
    bg = pygame.transform.smoothscale(
        bg_original, (SCREEN_WIDTH, SCREEN_HEIGHT)) if bg_original else None

    move_sound = None
    good_sound = None
    bad_sound = None
    try:
        move_sound = pygame.mixer.Sound(
            os.path.join('assets', 'sounds', 'mov.mp3'))
    except pygame.error:
        move_sound = None
    try:
        good_sound = pygame.mixer.Sound(
            os.path.join('assets', 'sounds', 'good-apple.wav'))
    except pygame.error:
        good_sound = None
    try:
        bad_sound = pygame.mixer.Sound(
            os.path.join('assets', 'sounds', 'bad-apple.wav'))
    except pygame.error:
        bad_sound = None

    all_sprites = pygame.sprite.Group()
    apples = pygame.sprite.Group()
    player = Player()
    all_sprites.add(player)

    total_collected = 0
    good_collected = 0
    bad_collected = 0

    msg_text = None
    msg_color = WHITE
    msg_timer = 0

    shake_timer = 0
    shake_amplitude = 0

    move_cooldown = 0
    # Preload apple image paths and classifier (used only at hit time now)
    asset_paths = gather_apple_image_paths()
    classifier = get_classifier()
    running = True
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                running = False
            elif event.type == pygame.VIDEORESIZE:

                SCREEN_WIDTH, SCREEN_HEIGHT = event.w, event.h
                screen = pygame.display.set_mode(
                    (SCREEN_WIDTH, SCREEN_HEIGHT), pygame.RESIZABLE)
                if bg_original:
                    bg = pygame.transform.smoothscale(
                        bg_original, (SCREEN_WIDTH, SCREEN_HEIGHT))

                font = pygame.font.Font(None, max(24, SCREEN_WIDTH // 40))

                player.rect.bottom = SCREEN_HEIGHT
                if player.rect.right > SCREEN_WIDTH:
                    player.rect.right = SCREEN_WIDTH
                if player.rect.left < 0:
                    player.rect.left = 0

        keys = pygame.key.get_pressed()
        if move_cooldown == 0 and (keys[pygame.K_LEFT] or keys[pygame.K_RIGHT]):
            if move_sound:
                move_sound.play()
            move_cooldown = 6
        if move_cooldown > 0:
            move_cooldown -= 1

        if random.random() < 0.0080:
            a = Apple(asset_paths)
            all_sprites.add(a)
            apples.add(a)

        all_sprites.update()

        hits = pygame.sprite.spritecollide(player, apples, True)
        for hit in hits:
            # Classify now if not already done
            if not hit.predicted:
                if classifier.available():
                    result_good, conf = classify_surface(hit.image)
                    hit.is_good = result_good
                    hit.confidence = conf
                else:
                    hit.is_good = True  # fallback bias
                    hit.confidence = 0.5
                hit.predicted = True
            is_good = bool(hit.is_good)
            total_collected += 1
            if is_good:
                good_collected += 1
                if good_sound:
                    good_sound.play()
                msg_text = f"Good Apple + Basket (conf {hit.confidence:.2f})"
                msg_color = GREEN
                msg_timer = 60
            else:
                bad_collected += 1
                if bad_sound:
                    bad_sound.play()
                msg_text = f"Bad Apple Discarded (conf {hit.confidence:.2f})"
                msg_color = RED
                msg_timer = 60
                shake_timer = 20
                shake_amplitude = 10

        offset_x = 0
        offset_y = 0
        if shake_timer > 0:
            offset_x = random.randint(-shake_amplitude, shake_amplitude)
            offset_y = random.randint(-shake_amplitude//2, shake_amplitude//2)
            shake_timer -= 1
            if shake_timer == 0:
                shake_amplitude = 0
        if bg:
            screen.blit(bg, (0 + offset_x, 0 + offset_y))
        else:
            screen.fill(SKY_BLUE)
            pygame.draw.rect(screen, JUNGLE_GREEN,
                             (0 + offset_x, SCREEN_HEIGHT - GROUND_HEIGHT + offset_y, SCREEN_WIDTH, GROUND_HEIGHT))

        for spr in all_sprites:
            screen.blit(spr.image, (spr.rect.x +
                        offset_x, spr.rect.y + offset_y))

        source_tag = "ML" if classifier.available() else "RANDOM"
        line1 = f"Total Apples: {total_collected} ({source_tag})"
        line2 = f"Good Apples: {good_collected}"
        line3 = f"Bad Apples: {bad_collected}"
        font = pygame.font.Font("assets/ByteBounce.ttf", 40)
        l1 = font.render(line1, True, WHITE)
        l1s = font.render(line1, True, BLACK)
        l2 = font.render(line2, True, WHITE)
        l2s = font.render(line2, True, BLACK)
        l3 = font.render(line3, True, WHITE)
        l3s = font.render(line3, True, BLACK)
        y = 10
        screen.blit(l1s, (24, y + 4))
        screen.blit(l1, (20, y))
        y += font.get_linesize()
        screen.blit(l2s, (24, y + 4))
        screen.blit(l2, (20, y))
        y += font.get_linesize()
        screen.blit(l3s, (24, y + 4))
        screen.blit(l3, (20, y))

        if msg_timer > 0 and msg_text:
            msg_surface = font.render(msg_text, True, msg_color)
            mx = (SCREEN_WIDTH - msg_surface.get_width()) // 2
            screen.blit(msg_surface, (mx, 20))
            msg_timer -= 1

        pygame.display.flip()
        clock.tick(FPS)

    pygame.quit()
    sys.exit()


if __name__ == '__main__':
    main()
