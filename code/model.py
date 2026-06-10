import time
import numpy as np
from random import randint
import os

from utils import *
from scipy import special
import argparse
from skimage.transform import resize
import torch
import numpy as np


# DEFINE PARAMETERS OF SPECKLE AND NORMALIZATION FACTOR
#__________________________________
# values for radarsat training data
#__________________________________




#____________________________________________
# values for the land training data
'''
M_HH = 9.073521614074707
m_HH = 3.2671231031417847 

M_HV = 8.299820452928543 
m_HV = 2.6049866378307343
'''





class AE(torch.nn.Module):

    def __init__(self,batch_size,eval_batch_size,device):
        super().__init__()

        self.batch_size=batch_size
        self.eval_batch_size=eval_batch_size
        self.device=device

        self.x = None
        self.height = None
        self.width = None
        self.out_channels = None
        self.kernel_size_cv2d = None
        self.stride_cv2d = None
        self.padding_cv2d = None
        self.kernel_size_mp2d = None
        self.stride_mp2d = None
        self.padding_mp2d = None
        self.alpha = None
        self.pool = torch.nn.MaxPool2d(kernel_size=2, stride=2)
        self.leaky = torch.nn.LeakyReLU(0.1)
        self.sigmoid = torch.nn.Sigmoid()

        self.enc0 = torch.nn.Conv2d(in_channels=6, out_channels=48, kernel_size=(3, 3), stride=(1, 1),
                                    padding='same')
        self.enc1 = torch.nn.Conv2d(in_channels=48, out_channels=48, kernel_size=(3, 3), stride=(1, 1),
                                    padding='same')
        self.enc2 = torch.nn.Conv2d(in_channels=48, out_channels=48, kernel_size=(3, 3), stride=(1, 1),
                                    padding='same')
        self.enc3 = torch.nn.Conv2d(in_channels=48, out_channels=48, kernel_size=(3, 3), stride=(1, 1),
                                    padding='same')
        self.enc4 = torch.nn.Conv2d(in_channels=48, out_channels=48, kernel_size=(3, 3), stride=(1, 1),
                                    padding='same')
        self.enc5 = torch.nn.Conv2d(in_channels=48, out_channels=48, kernel_size=(3, 3), stride=(1, 1),
                                    padding='same')
        self.enc6 = torch.nn.Conv2d(in_channels=48, out_channels=48, kernel_size=(3, 3), stride=(1, 1),
                                    padding='same')

        self.dec5 = torch.nn.Conv2d(in_channels=96, out_channels=96, kernel_size=(3, 3), stride=(1, 1),
                                    padding='same')
        self.dec5b = torch.nn.Conv2d(in_channels=96, out_channels=96, kernel_size=(3, 3), stride=(1, 1),
                                     padding='same')
        self.dec4 = torch.nn.Conv2d(in_channels=144, out_channels=96, kernel_size=(3, 3), stride=(1, 1),
                                    padding='same')
        self.dec4b = torch.nn.Conv2d(in_channels=96, out_channels=96, kernel_size=(3, 3), stride=(1, 1),
                                     padding='same')
        self.dec3 = torch.nn.Conv2d(in_channels=144, out_channels=96, kernel_size=(3, 3), stride=(1, 1),
                                    padding='same')
        self.dec3b = torch.nn.Conv2d(in_channels=96, out_channels=96, kernel_size=(3, 3), stride=(1, 1),
                                     padding='same')
        self.dec2 = torch.nn.Conv2d(in_channels=144, out_channels=96, kernel_size=(3, 3), stride=(1, 1),
                                    padding='same')
        self.dec2b = torch.nn.Conv2d(in_channels=96, out_channels=96, kernel_size=(3, 3), stride=(1, 1),
                                     padding='same')
        self.dec1a = torch.nn.Conv2d(in_channels=96+6, out_channels=64, kernel_size=(3, 3), stride=(1, 1),
                                     padding='same')
        self.dec1b = torch.nn.Conv2d(in_channels=64, out_channels=32, kernel_size=(3, 3), stride=(1, 1),
                                     padding='same')
        self.dec1 = torch.nn.Conv2d(in_channels=32, out_channels=2, kernel_size=(3, 3), stride=(1, 1),
                                    padding='same')

        self.upscale2d = torch.nn.UpsamplingNearest2d(scale_factor=2)


    def forward(self,x ,batch_size):
        """  Defines a class for an autoencoder algorithm for an object (image) x

        An autoencoder is a specific type of feedforward neural networks where the
        input is the same as the
        output. It compresses the input into a lower-dimensional code and then
        reconstruct the output from this representation. It is a dimensionality
        reduction algorithm

        Parameters
        ----------
        x : np.array
        a numpy array containing image

        Returns
        ----------
        x-n : np.array
        a numpy array containing the denoised image i.e the image itself minus the noise

        """

        x=torch.reshape(x, [batch_size, 6, 256, 256])
        skips = [x]

        n = x
        #print('x input = ', x)
        # ENCODER
        n = self.leaky(self.enc0(n))
        n = self.leaky(self.enc1(n))
        n = self.pool(n)
        skips.append(n)

        n = self.leaky(self.enc2(n))
        n = self.pool(n)
        skips.append(n)

        n = self.leaky(self.enc3(n))
        n = self.pool(n)
        skips.append(n)

        n = self.leaky(self.enc4(n))
        n = self.pool(n)
        skips.append(n)

        n = self.leaky(self.enc5(n))
        n = self.pool(n)
        n = self.leaky(self.enc6(n))


        # DECODER
        n = self.upscale2d(n)
        n = torch.cat((n, skips.pop()), dim=1)
        n = self.leaky(self.dec5(n))
        n = self.leaky(self.dec5b(n))

        n = self.upscale2d(n)
        n = torch.cat((n, skips.pop()), dim=1)
        n = self.leaky(self.dec4(n))
        n = self.leaky(self.dec4b(n))

        n = self.upscale2d(n)
        n = torch.cat((n, skips.pop()), dim=1)
        n = self.leaky(self.dec3(n))
        n = self.leaky(self.dec3b(n))

        n = self.upscale2d(n)
        n = torch.cat((n, skips.pop()), dim=1)
        n = self.leaky(self.dec2(n))
        n = self.leaky(self.dec2b(n))

        n = self.upscale2d(n)
        n = torch.cat((n, skips.pop()), dim=1)
        n = self.leaky(self.dec1a(n))
        n = self.leaky(self.dec1b(n))

        n = self.dec1(n)

        #n = self.leaky(n)
        #print('n = ', n)

        return x[:, [2, 3], :, :]  -n


    def loss_function(self, output, input, target, batch_size):
      """ Defines and runs the loss function

      Parameters
      ----------
      output :
      target :
      batch_size :

      Returns
      ----------
      loss: float
          The value of loss given your output, target and batch_size

      """
      #target = torch.squeeze(target)
      fnesz_HH = torch.exp(2 * target[:, 0, :, :, 2] * (M_HH - m_HH) + 2 * m_HH)
      fnesz_HV =  torch.exp(2 * target[:, 1, :, :, 2] * (M_HV - m_HV) + 2 * m_HV)

      I1 = 2 * target[:, 0, :, :, 0] * (M_HH - m_HH) + 2 * m_HH # + fnesz[:, 0, :, :]
      I2 = 2 * target[:, 1, :, :, 0] * (M_HV - m_HV) + 2 * m_HV # + fnesz[:, 1, :, :]
      # print('input = ', input.size())
      # print('output = ', output.size())
      #print(torch.mean(I1))
      #print(torch.mean(I2))

      r1 = torch.exp(2 * output[:, 0, :, :] * (M_HH - m_HH) + 2 * m_HH)
      r1 = r1 + fnesz_HH
      #r1 = torch.log(2 * output[:, 0, :, :] * (M_HH - m_HH) + 2 * m_HH + fnesz[:, 0, :, :] + 1e-6)

      r2 = torch.exp(2 * output[:, 1, :, :] * (M_HV - m_HV) + 2 * m_HV)
      r2 = r2 + fnesz_HV
      #r2 = torch.log(2 * output[:, 1, :, :] * (M_HV - m_HV) + 2 * m_HV + fnesz[:, 1, :, :] + 1e-6)

      #print(torch.mean(torch.log(r1)))
      #print(torch.mean(torch.log(r2)))

      #print('r1 term ====> ', torch.mean(r1 - I1)) # + torch.exp(I1-r1)  ))
      #print('r1 term ====> ', torch.mean(torch.exp(I1-r1)  ))

      #print('r2 term ====> ', torch.mean(torch.exp(I2 - r2)))

      loss = torch.mean( torch.log(r1+1e-6) - I1 + torch.exp(I1-torch.log(r1+1e-6))  ) + torch.mean(  torch.log(r2+1e-6) - I2 + torch.exp(I2-torch.log(r2+1e-6))  )

      return loss





    def training_step(self, batch, target, batch_number, batch_size):

      """ Train the model with the training set

      Parameters
      ----------
      batch : a subset of the training date
      batch_number : ID identifying the batch

      Returns
      -------
      loss : float
        The value of loss given the batch

      """
      # sample the L value in [9,15], L is integer

      y1 = batch
      y1 = y1.to(self.device)  # input
      y2 = target
      y2 = y2.to(self.device)  # target

      #y1[:,:,:,:,:] => [1, HH/HV, 256, 256, I/sigma/diffclip]
      feed = torch.zeros([batch_size, 6, 256, 256], dtype=torch.float32)
      feed[:, :2, :, :] = y1[:,:,:,:,0]
      feed[:, 2:4, :, :] = y1[:, :, :, :, 1] #change 0 to 1
      feed[:, 4:, :, :] = y1[:, :, :, :, 2] #change 0 to 2
      feed = feed.to(self.device)

      out = self.forward(feed,self.batch_size)

      loss = self.loss_function(out, y1, y2,self.batch_size)

      return loss



    def validation_step(self, batch,image_num,epoch_num,eval_files,eval_set,sample_dir, batch_size):
      """ Test the model with the validation set

      Parameters
      ----------
      batch : a subset of data
      image_num : an ID identifying the feeded image
      epoch_num : an ID identifying the epoch
      eval_files : .npy files used for evaluation in training
      eval_set : directory of dataset used for evaluation in training

      Returns
      ----------
      output_clean_image : a np.array

      """

      y = torch.squeeze(batch) #size[2, 256, 256, 3]
      #y = y.to(self.device)


      feed = torch.zeros([6, 256, 256], dtype=torch.float32)
      feed[:2, :, :] = y[:, :, :, 0]
      print('y 0 = ', y[:, :, :, 0])
      feed[2:4, :, :] = y[:, :, :, 1]
      print('y 1 = ', y[:, :, :, 1])
      feed[4:, :, :] = y[:, :, :, 2]
      print('y 2 = ', y[:, :, :, 2])
      feed = feed.to(self.device)

      out = self.forward(feed, self.eval_batch_size)

      # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # #

      noisyimage = denormalize_sar(np.asarray(y.numpy())[0,:,:,0], 'HH')
      print("noisy images shape = ", noisyimage.shape)
      print(noisyimage)
      corrected = np.stack( (denormalize_sar(np.asarray(y.numpy())[0, :, :, 1], 'HH'), denormalize_sar(np.asarray(y.numpy())[1, :, :, 1], 'HV')) , axis=0)

      outputimage_hh = denormalize_sar(np.asarray(out[0, 0, :, :].cpu().numpy()), 'HH')
      print(np.asarray(out[0, 0, :, :].cpu().numpy()))
      print(outputimage_hh)
      outputimage_hv = denormalize_sar(np.asarray(out[0, 1, :, :].cpu().numpy()), 'HV')

      # rename and save
      imagename = eval_files[image_num].replace(eval_set, "")
      imagename = imagename.replace('.npy', '_epoch_' + str(epoch_num) + '.npy')

      save_sar_images(outputimage_hh, outputimage_hv, noisyimage, corrected,
                      imagename, sample_dir, noisy_bool=True)

      



























    def test_step(self, im, image_num, test_files, test_set, test_dir, simulated):
        
        pat_size = 256 
        
        stride = 64
        
        # Pad the image
        # im on gpu ie tensor
        # dimension == [1,1,h,w,1]
        im = torch.squeeze(im) #[2,256,256,3]
        #im = im[:,:256,:256,:]
        im_h_start, im_w_start = im.size(dim=1), im.size(dim=2)
        print(im.shape)

        #if im_h_start==256:
        #    print('image is too small...')
        #    return 0
        
        
        #downsample to remove spatial correlation
 
        print('downsampling')
        #im = im[0, :, :, ::2, ::2]
        #im = im[0, :, :, :, :]

                
        
        im_h, im_w = im.size(dim=1), im.size(dim=2)
        
        test___ = 0

        feed = torch.zeros([6, im_h, im_w], dtype=torch.float32)
        feed[:2, :, :] = im[:, :, :, 0]
        #print('y 0 = ', im[:, :, :, 0])
        feed[2:4, :, :] = im[:, :, :, 1]
        #print('y 1 = ', im[:, :, :, 1])
        feed[4:, :, :] = im[:, :, :, 2]
        #print('y 2 = ', im[:, :, :, 2])


        
        count_image = np.zeros((2, im_h, im_w))
        out = np.zeros((2, im_h, im_w))
        
        if im_h==pat_size:
                x_range = list(np.array([0]))
        else:
            x_range = list(range(0, im_h - pat_size, stride))
            if (x_range[-1] + pat_size) < im_h: x_range.extend(range(im_h - pat_size, im_h - pat_size + 1))

        if im_w==pat_size:
            y_range = list(np.array([0]))
        else:
            y_range = list(range(0, im_w - pat_size, stride))
            if (y_range[-1] + pat_size) < im_w: y_range.extend(range(im_w - pat_size, im_w - pat_size + 1))
                    
                    
        #testing by patch
        for x in x_range:
                for y in y_range:
                    test___ += 1
                    patch_test = feed[: ,x:x + pat_size, y:y + pat_size]
                    patch_test = patch_test.to(self.device)
                    
                    tmp_ = self.forward(patch_test, self.eval_batch_size)
                    tmp_im = np.squeeze(np.asarray(tmp_.cpu().numpy()))
                    
                    tmp = np.stack((denormalize_sar(tmp_im[0, :, :], 'HH'),
                      denormalize_sar(tmp_im[1, :, :], 'HV')), axis=0)
                    #print(tmp)

                    
                    out[:, x:x + pat_size, y:y + pat_size] = out[:, x:x + pat_size, y:y + pat_size] + tmp
                    
                    count_image[:, x:x + pat_size, y:y + pat_size] = count_image[:, x:x + pat_size, y:y + pat_size] + np.ones((2, pat_size, pat_size))
                    
                    
        out = out/count_image
        #out is de-normalized
        print('test count = ', test___)

        print('upsampling')
        #out = resize(out, (2, im_h_start, im_w_start))

        imagename = test_files[image_num].replace(test_set, "")
        #imagename = test_files[0].replace(test_set, "").replace('.npy', '_'+str(image_num)+'.npy') ## change
        print('image name : ', imagename)


        print(out)
        corrected = np.stack((denormalize_sar(np.asarray(im.numpy())[0, :, :, 1], 'HH'),
                              denormalize_sar(np.asarray(im.numpy())[1, :, :, 1], 'HV')), axis=0)

        im = np.asarray(im.cpu().numpy())
        save_sar_images(resize(out[0, :, :], (im_h_start, im_w_start)),
                        resize(out[1, :, :], (im_h_start, im_w_start)), corrected[0, :, :],
                        corrected, imagename, test_dir, noisy_bool=True)

        #save_sar_images(out[0, :, :],
        #                out[1, :, :], im[0, 0, :, :], imagename,
        #                test_dir, noisy_bool=False)

        #save_sar_images(outputimage_hh, outputimage_hv, noisyimage, corrected,
        #                imagename, sample_dir, noisy_bool=True)



    def test_step_real_data(self, im, image_num, test_files, test_set, test_dir, simulated):

        pat_size = 256

        stride = 12

        # Pad the image
        # im on gpu ie tensor
        # dimension == [1,1,h,w,1]
        im = torch.squeeze(im)  # [2,256,256,3]
        #im = im[:, :256, :256, :]
        im_h_start, im_w_start = im.size(dim=1), im.size(dim=2)
        print(im.shape)

        # if im_h_start==256:
        #    print('image is too small...')
        #    return 0

        # downsample to remove spatial correlation

        print('downsampling')
        im = im[:, ::2, ::2,:]

        im_h, im_w = im.size(dim=1), im.size(dim=2)
        print((im_h, im_w))

        test___ = 0

        feed = torch.zeros([6, im_h, im_w], dtype=torch.float32)
        feed[:2, :, :] = im[:, :, :, 0]
        # print('y 0 = ', im[:, :, :, 0])
        feed[2:4, :, :] = im[:, :, :, 1]
        # print('y 1 = ', im[:, :, :, 1])
        feed[4:, :, :] = im[:, :, :, 2]
        # print('y 2 = ', im[:, :, :, 2])

        count_image = np.zeros((2, im_h, im_w))
        out = np.zeros((2, im_h, im_w))

        if im_h == pat_size:
            x_range = list(np.array([0]))
        else:
            x_range = list(range(0, im_h - pat_size, stride))
            if (x_range[-1] + pat_size) < im_h: x_range.extend(
                range(im_h - pat_size, im_h - pat_size + 1))

        if im_w == pat_size:
            y_range = list(np.array([0]))
        else:
            y_range = list(range(0, im_w - pat_size, stride))
            if (y_range[-1] + pat_size) < im_w: y_range.extend(
                range(im_w - pat_size, im_w - pat_size + 1))

        # testing by patch
        for x in x_range:
            for y in y_range:
                test___ += 1
                patch_test = feed[:, x:x + pat_size, y:y + pat_size]
                patch_test = patch_test.to(self.device)

                tmp_ = self.forward(patch_test, self.eval_batch_size)
                tmp_im = np.squeeze(np.asarray(tmp_.cpu().numpy()))

                tmp = np.stack((denormalize_sar(tmp_im[0, :, :], 'HH'),
                                denormalize_sar(tmp_im[1, :, :], 'HV')), axis=0)
                # print(tmp)

                out[:, x:x + pat_size, y:y + pat_size] = out[:, x:x + pat_size,
                                                         y:y + pat_size] + tmp

                count_image[:, x:x + pat_size, y:y + pat_size] = count_image[:, x:x + pat_size,
                                                                 y:y + pat_size] + np.ones(
                    (2, pat_size, pat_size))

        out = out / count_image
        # out is de-normalized
        print('test count = ', test___)

        print('upsampling')
        out = resize(out, (2, im_h_start, im_w_start))

        imagename = test_files[image_num].replace(test_set, "")
        # imagename = test_files[0].replace(test_set, "").replace('.npy', '_'+str(image_num)+'.npy') ## change
        print('image name : ', imagename)

        print(out)
        corrected = np.stack((denormalize_sar(np.asarray(im.numpy())[0, :, :, 1], 'HH'),
                              denormalize_sar(np.asarray(im.numpy())[1, :, :, 1], 'HV')),
                             axis=0)


        save_sar_images(resize(out[0, :, :], (im_h_start, im_w_start)),
                        resize(out[1, :, :], (im_h_start, im_w_start)),
                        corrected[0, :, :], corrected, imagename, test_dir, noisy_bool=True)

        # save_sar_images(out[0, :, :],  #                out[1, :, :], im[0, 0, :, :], imagename,  #                test_dir, noisy_bool=False)

        # save_sar_images(outputimage_hh, outputimage_hv, noisyimage, corrected,  #                imagename, sample_dir, noisy_bool=True)


