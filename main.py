# 1. 导入必要的库
import tensorflow as tf
from tensorflow.keras.layers import Dense, Flatten, Reshape, LeakyReLU
from tensorflow.keras.models import Sequential
import numpy as np
import matplotlib.pyplot as plt

# 2. 加载并预处理 MNIST 数据集
(x_train, _), (_, _) = tf.keras.datasets.mnist.load_data()

# 将像素值从 0-255 归一化到 -1 到 1 范围 (这对于GAN的稳定性很重要)
x_train = (x_train.astype('float32') - 127.5) / 127.5

# 将数据集扁平化，因为我们使用全连接层
# 图像原始尺寸是 (28, 28)，扁平化后是 784
x_train = x_train.reshape(x_train.shape[0], 784)

# 定义一些超参数
latent_dim = 100  # 输入给生成器的随机噪声向量的维度
img_shape = (784,)


# 3. 构建生成器 (Generator)
# 它的任务：将一个随机噪声向量 (latent_dim) 转换为一张图像 (img_shape)
def build_generator():
    model = Sequential([
        # 输入层：接收随机噪声
        Dense(256, input_dim=latent_dim),
        LeakyReLU(alpha=0.2),  # 使用LeakyReLU激活函数，有助于缓解梯度消失

        Dense(512),
        LeakyReLU(alpha=0.2),

        # 输出层：输出一个784维的向量，并使用tanh激活函数使其范围在-1到1之间
        Dense(784, activation='tanh')
    ])
    return model


# 4. 构建判别器 (Discriminator)
# 它的任务：接收一张图像 (img_shape)，判断其真伪
def build_discriminator():
    model = Sequential([
        # 输入层：接收一张扁平化的图像
        Dense(512, input_dim=784),
        LeakyReLU(alpha=0.2),

        Dense(256),
        LeakyReLU(alpha=0.2),

        # 输出层：输出一个单一的数值，使用sigmoid激活函数判断真伪概率
        Dense(1, activation='sigmoid')
    ])
    return model


# 5. 构建并编译组合模型 (GAN)
# 创建优化器
optimizer = tf.keras.optimizers.Adam(0.0002, 0.5)

# --- 创建并编译判别器 ---
discriminator = build_discriminator()
discriminator.compile(loss='binary_crossentropy',
                      optimizer=optimizer,
                      metrics=['accuracy'])

# --- 创建生成器 ---
generator = build_generator()

# --- 构建完整的GAN模型 ---
# 在这个组合模型中，我们只训练生成器
discriminator.trainable = False  # 冻结判别器的权重

# GAN的输入是噪声，输出是判别器对生成图像的判断
gan_input = tf.keras.Input(shape=(latent_dim,))
fake_img = generator(gan_input)
gan_output = discriminator(fake_img)

# 创建并编译GAN模型
gan = tf.keras.Model(gan_input, gan_output)
gan.compile(loss='binary_crossentropy', optimizer=optimizer)

# 打印模型结构
print("--- 判别器结构 ---")
discriminator.summary()
print("\n--- 生成器结构 ---")
generator.summary()
print("\n--- GAN 结构 ---")
gan.summary()


# 6. 训练 GAN
def train_gan(epochs, batch_size=128, sample_interval=50):
    # 为真实图像和伪造图像创建标签
    real = np.ones((batch_size, 1))
    fake = np.zeros((batch_size, 1))

    for epoch in range(epochs):
        # ---------------------
        #  训练判别器
        # ---------------------

        # 随机选择一批真实图像
        idx = np.random.randint(0, x_train.shape[0], batch_size)
        real_imgs = x_train[idx]

        # 生成一批伪造图像
        noise = np.random.normal(0, 1, (batch_size, latent_dim))
        gen_imgs = generator.predict(noise)

        # 训练判别器 (分别在真实图像和伪造图像上进行)
        d_loss_real = discriminator.train_on_batch(real_imgs, real)
        d_loss_fake = discriminator.train_on_batch(gen_imgs, fake)
        d_loss = 0.5 * np.add(d_loss_real, d_loss_fake)

        # ---------------------
        #  训练生成器
        # ---------------------

        # 生成新的噪声
        noise = np.random.normal(0, 1, (batch_size, latent_dim))

        # 训练生成器，目标是让判别器将伪造图像误判为“真实” (标签为1)
        g_loss = gan.train_on_batch(noise, real)

        # 打印训练进度
        if epoch % sample_interval == 0:
            print(
                f"Epoch {epoch}/{epochs} [D loss: {d_loss[0]:.4f}, acc.: {100 * d_loss[1]:.2f}%] [G loss: {g_loss:.4f}]")
            sample_images(epoch)


# 辅助函数：生成并保存图像
def sample_images(epoch):
    r, c = 5, 5
    noise = np.random.normal(0, 1, (r * c, latent_dim))
    gen_imgs = generator.predict(noise)

    # 将图像像素值从 -1,1 恢复到 0,1
    gen_imgs = 0.5 * gen_imgs + 0.5

    fig, axs = plt.subplots(r, c)
    cnt = 0
    for i in range(r):
        for j in range(c):
            # 将784维向量恢复为28x28的图像
            axs[i, j].imshow(gen_imgs[cnt, :].reshape(28, 28), cmap='gray')
            axs[i, j].axis('off')
            cnt += 1
    # 可以选择保存图像
    # fig.savefig(f"mnist_{epoch}.png")
    plt.show()
    plt.close()


# 开始训练！
# 注意：GAN的训练可能需要较长时间才能看到好的结果。
# 初始的几千个epoch生成的图像可能都是无意义的噪声。
train_gan(epochs=10000, batch_size=32, sample_interval=1000)