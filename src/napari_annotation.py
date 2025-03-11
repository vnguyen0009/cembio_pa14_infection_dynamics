#!/usr/bin/env python3
# -*-coding:utf-8 -*-
'''
@File    :   Untitled-1
@Time    :   2025/03/11 12:31:46
@Author  :   Vy Nguyen 
@Desc    :   None
'''
import tifffile
import os
import cv2
import numpy as np

class mySet_folder:
    def __init__(self,file_list,save_path):
        self.save_path = save_path
        #self.set_name = set_name

        self.file_list = file_list 

        self.current_im_fname = None # index of the current image
        self.current_data = None # stack of the current image
        self.completed_fname = [] # list of idexes already looked at
        self.saved_fname = []
        self.skipped_fname = []
        self.q = file_list.copy() #np.arange(self.num_w).tolist() # queue storing a list of indexes of for all worms. pop from here to get next index and remove it from this list
        
    def get_next_im(self):
        self.current_im_fname = self.q.pop()
        self.file_base = os.path.basename(self.current_im_fname)
        self.completed_fname.append(self.current_im_fname)        
        
        in_img = tifffile.imread(self.current_im_fname)
        self.current_data = cv2.normalize(in_img, None, 0, 255,cv2.NORM_MINMAX, dtype=cv2.CV_8U)
        #colony_mask = tifffile.imread(os.path.join(self.colony_seg_path, self.file_base))[0]
        #self.current_data[:,colony_mask == 0] = 0
        
        return self.current_data
    
def open_im(viewer,stack):
    """Function to open an image stack in napari

    Parameters
    ----------
    viewer : napari.Viewer
    stack : numpy.array
        Numpy array with shape length 3 where the first axis is channel, 
        second is rows and third is columns of an array
    """
    if len(stack.shape)>2 and stack.shape[0]>1:
        viewer.add_image(
            stack,
            channel_axis=0,
            name=[f"BF",f"Chan 1", f"Chan 2"],
            colormap=["gray", "green", "red"]
        )
    else:
        viewer.add_image(
            stack,
            channel_axis=0,
            name=[f"Pos {0}, Channel Brightfield"],
            contrast_limits=[[np.min(stack), np.max(stack)]]
                             )
        
def open_mask(viewer,label, name='annotation'):
    """Function to add a mask to a napari.Viewer object

    Parameters
    ----------
    viewer : napari.Viewer
    label : numpy.array
        Numpy array that will be added to the viewer and may already contain
        annotations. None is used as input, a mask will be created using the 
        shape of the stack already opened in napari.Viewer
    name : str, optional
        Name for label layer to be added, by default 'annotation'
    """
    if label is None:
        shape = viewer.layers[0].data.shape[-2:]
        labels = np.zeros(shape,dtype = np.uint16)
    else:
        labels = label
    anot_layer = viewer.add_labels(labels, name=name, opacity=0.5)
    anot_layer.brush_size = 15
    anot_layer.mode = 'paint'    

    
def open_ims_and_mask(viewer,next_data,myS):
    """Function to open the next image in mySet_folder object

    Parameters
    ----------
    viewer : napari.Viewer
    next_data : numpy.array
    myS : mySet_folder
        Object containing queue of images to be annotated
    """
    ims = next_data
    
    print(myS.file_base)
    #mask = next_data[[0],...]
    #mask = np.zeros(ims.shape[-2:],dtype = np.uint16)
    open_im(viewer,ims)
    open_mask(viewer,None, name='worm_annotations')
    
def save_good_open_next(viewer,myS, track_fh):
    """Function to save the current annotation and 
    open the next image to be annotated

    Parameters
    ----------
    viewer : napari.Viewer
    myS : mySet_folder
        Object containing queue of images to be annotated
    track_fh : str
        Path to cvs file containing paths to files already annotated and their status
    """
    if myS.current_im_fname is None:
        print('opening stack')
        open_ims_and_mask(viewer,myS.get_next_im(), myS)
        
    else:
        #names = [l.name for l in viewer.layers]
        layers = [l.data.astype(np.uint8) for l in viewer.layers if l.name == 'worm_annotations']
        
        stacked_images = np.stack(layers, axis=0)
        
        out_fh = os.path.join(myS.save_path,os.path.splitext(myS.file_base)[0]+'_annot.tiff')
        print(f"Saving {myS.current_im_fname}...")
        tifffile.imwrite(out_fh,stacked_images)
        
        # write out annotated to file for easier tracking
        with open(track_fh, 'a') as fh:
            fh.write(f"{myS.current_im_fname},{out_fh},annotated\n")
        try:
            viewer.layers.clear()
            myS.saved_fname.append(out_fh)
            open_ims_and_mask(viewer,myS.get_next_im(), myS)
        except IndexError:
            print('finished anotating set')

def skip_open_next(viewer,myS, track_fh):
    """Function to skip current image in viewer and open next image

    Parameters
    ----------
    viewer : napari.Viewer
    myS : mySet_folder
        Object containing queue of images to be annotated
    track_fh : str
        Path to cvs file containing paths to files already annotated and their status
    """
    if myS.current_im_fname is None:
        print('opening stack')
        open_ims_and_mask(viewer,myS.get_next_im(), myS)
    else:
        try:
            viewer.layers.clear()
            myS.skipped_fname.append(myS.current_im_fname)
            print(f"Skipping {myS.current_im_fname}...")
            # write out annotated to file for easier tracking
            with open(track_fh, 'a') as fh:
                fh.write(f"{myS.current_im_fname},{None},skipped\n")
            
            open_ims_and_mask(viewer,myS.get_next_im(), myS)
        except IndexError:
            print('finished anotating set')