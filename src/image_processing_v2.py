#!/usr/bin/env python3
# -*-coding:utf-8 -*-
'''
@File    :   image_processing.py
@Time    :   2025/03/10 16:51:39
@Author  :   Vy Nguyen 
@Desc    :   None
'''
import os
import numpy as np
import cv2
import tifffile

'''
Functions for exporting tiles and creating flatfield references
'''

def import_and_process_flatfield_refs(paths, darkfield):
    """Function to read in a list of images, perform darkfield correction and calculate the median pixel intensity value for each pixel location

    Parameters
    ----------
    paths : list
        List containing paths to images where darkfield correction will be applied to the median value will be determined for each pixel position
    darkfield : np.array
        Darkfield image
    """
    darkfield_axes = len(darkfield.shape)
    
    if darkfield_axes > 2:
        print('Darkfield reference can only have 2 axes')
        return()
    
    axes = len(tifffile.imread(paths[0]).shape)
    if axes > 2:
        imgs = [tifffile.imread(p)[0].astype(np.float32) for p in paths]
    else:
        imgs = [tifffile.imread(p).astype(np.float32) for p in paths]
    
    sub_img = np.array([np.subtract(i, darkfield) for i in imgs])
    
    if sub_img.shape[0] < 2:
        ref_img = cv2.GaussianBlur(sub_img, (3,3),0)
    else:
        ref_img = np.median(sub_img, axis=0)
    return(ref_img)
    
def make_ref_imgs(exp_dict, bf_dir):
    # get paths for reference images
    ## Get paths for darkfield images
    darkfield_path = exp_dict.get('darkfield_path')

    ## Get paths for brightfield references
    bf_files = os.listdir(bf_dir)
    bf_fh = [os.path.join(bf_dir,f) for f in bf_files]

    ## Get paths for fluorescent flatfield images
    gfp_fh = exp_dict.get('gfp_path')
    rfp_fh = exp_dict.get('rfp_path')
    bfp_fh = exp_dict.get('bfp_path')

    # read in darkfield and get median for each pixel location
    darkfields = np.array([tifffile.imread(d).astype(np.float32) for d in darkfield_path])
    test_img_shape = tifffile.imread(bf_fh[0]).shape
    #print(test_img_shape)
    #print(darkfields.shape)
    if len(darkfields.shape) < 3:
        darkfield = np.zeros(test_img_shape)
    else:
        darkfield = np.median(darkfields, axis=0)

    # subtract darkfield from flatfield references and get median intensity or each pixel or average pixel intensities using guassian blur
    ref_bf = import_and_process_flatfield_refs(bf_fh, darkfield[0])
    ref_gfp = import_and_process_flatfield_refs(gfp_fh, darkfield[1])
    ref_rfp = import_and_process_flatfield_refs(rfp_fh, darkfield[2])

    if bfp_fh != None:
        ref_bfp = import_and_process_flatfield_refs(bfp_fh, darkfield[3])
        ref_img = np.array([ref_bf, ref_gfp, ref_rfp, ref_bfp])
    else:
        ref_img = np.array([ref_bf, ref_gfp, ref_rfp])
        
    return(darkfield, ref_img)


def get_tile_pos(reader):
    tile_info = reader.get_all_mosaic_tile_bounding_boxes(T=0, C=0)
    map_coord = {tle.dimension_coordinates['M'] : [bbox.y, bbox.x] for (tle , bbox) in tile_info.items()}

    tile_x = set([val.x for val in tile_info.values()])
    tile_y = set([val.y for val in tile_info.values()])

    x_coord = sorted(list(tile_x))
    y_coord = sorted(list(tile_y))

    map_x, map_y  = np.meshgrid(x_coord, y_coord)

    remap_coord = {k: np.argwhere((map_x==v[1]) & (map_y==v[0]))[0] for k,v in map_coord.items()}
    return(remap_coord)

def export_tiles(reader, sample_dir, map_coord):
    shp = reader.get_dims_shape()[0]

    chunk_shape = (list(shp['C'])[1], # C
                list(shp['Y'])[1], # Y
                list(shp['X'])[1] # X
                )
    if 'T' in shp:
        for t in range(list(shp['T'])[1]):
            os.makedirs(f"{sample_dir}_T={t}",exist_ok=True)
            for m in range(list(shp['M'])[1]):
                img = reader.read_image(M=m, T=t)[0]
                img = np.reshape(img, chunk_shape)
                coord = map_coord[m]
                
                # Create new file name
                fh = f"{sample_dir}_T={t}/X_{coord[1]}_Y_{coord[0]}.tif"
                
                tifffile.imwrite(fh, data=img, metadata={"axes": "CYX"}, imagej=True)
    else:
        os.makedirs(f"{sample_dir}",exist_ok=True)
        for m in range(list(shp['M'])[1]):
            img = reader.read_image(M=m)[0]
            img = np.reshape(img, chunk_shape)
            coord = map_coord[m]
            
            # Create new file name
            fh = f"{sample_dir}/X_{coord[1]}_Y_{coord[0]}.tif"
            
            tifffile.imwrite(fh, data=img, metadata={"axes": "CYX"}, imagej=True)

# Crop images so we don't need to deal with the black borders that are a result of stitching
def crop_image_percent(img, p):
    C, Y, X = img.shape
    
    crop_x = int((X * p)/2)
    crop_y = int((Y * p)/2)
    
    bottom_X = X - crop_x
    bottom_Y = Y - crop_y
    
    new_img = img[:, crop_y:bottom_Y, crop_x:bottom_X]
    
    return(new_img)