import matplotlib.pyplot as plt
plt.figure()
plt.imshow(obs[0]['image'])
plt.axis('off')
plt.savefig('/home/syk/Project/dreamerv3-torch/pictures/3.svg', format='svg', bbox_inches='tight', pad_inches=0)