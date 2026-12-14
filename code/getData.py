import numpy as np
import os,sys
dirname = os.path.dirname(os.path.abspath(__file__))


def getInjections(sample_limit=False, min_mass=3, max_mass=None,
                    data_dir=os.path.join(dirname, '../input/')):

    """
    Function to load and preprocess found injections for use in numpyro likelihood functions.

    Parameters
    ----------
    sample_limit : bool or int
        If passed, restrict to the requested number of injections.
        Otherwise all available injections are used. Default `False` 
    min_mass : float
        Minimum mass below which to discard injections.
        Default `3.0`
    max_mass : float
        If provided, maximum mass above which to discard injections.
        Default `None`
    data_dir : str
        Directory containing preprocessed injections

    Returns
    ------- 
    injectionDict : dict
        Dictionary containing found injections and associated draw probabilities, for downstream use in hierarchical inference
    """

    # Load injections
    injectionFile = os.path.join(data_dir, "injectionDict_O1O2O3O4aO4b_FAR_1_in_1_semianalytic_SNR_10.pickle")
    injectionDict = np.load(injectionFile,allow_pickle=True)

    # Convert all lists to numpy arrays
    for key in injectionDict:
        if key!='nTrials' and key!='time' and key!='checksum':
            injectionDict[key] = np.array(injectionDict[key])

    # Select desired mass range
    to_keep = injectionDict['m2']>min_mass
    if max_mass:
        to_keep *= injectionDict['m1']<max_mass
    for key in injectionDict:
        if key!='nTrials' and key!='time' and key!='checksum':
            injectionDict[key] = injectionDict[key][to_keep]

    if sample_limit:
        originalCount = injectionDict['m1'].size
        injections_to_keep = np.random.choice(np.arange(injectionDict['m1'].size), size=sample_limit)
        for key in injectionDict:
            if key!='nTrials' and key!='time' and key!='checksum':
                injectionDict[key] = injectionDict[key][injections_to_keep]

        injectionDict['nTrials'] *= sample_limit/originalCount

    return injectionDict


def getSamples(sample_limit=2000, bbh_only=True, min_mass=3, max_mass=None,
               data_dir=os.path.join(dirname, '../input/')):

    """
    Function to load and preprocess BBH posterior samples for use in numpyro likelihood functions.
    
    Parameters
    ----------
    sample_limit : int
        Number of posterior samples to retain for each event, for use in population inference.
        Default `2000`.
    bbh_only : bool
        If True, will exclude samples for BNS, NSBH, and mass-gap events.
        Default `True`.
    min_mass : float
        Minimum mass below which to discard posterior samples.
        Default `3.0`
    max_mass : float or `None`
        Maximum mass above which to discard posterior samples.
        Default `None`
    data_dir : str
        Directory containing preprocessed sample dictionaries

    Returns
    -------
    sampleDict : dict
        Dictionary containing posterior samples, for downstream use in hierarchical inference
    """

    # Load dictionary with preprocessed posterior samples
    sampleDict = {}
    sampleDict.update(np.load(os.path.join(data_dir, 'sampleDict_FAR_1_in_1_yr.pickle'), allow_pickle=True))
    sampleDict.update(np.load(os.path.join(data_dir, 'sampleDict_GWTC4p1_cat_18965dda8_5_date_260614.npy'), allow_pickle=True)[()])
    sampleDict.update(np.load(os.path.join(data_dir, 'sampleDict_GWTC5p0_cat_29ebe06b7_25_date_260614.npy'), allow_pickle=True)[()])

    # Remove non-BBH events, if desired
    non_bbh = ['GW170817','S190425z','S190426c','S190814bv','S190917u','S200105ae','S200115j', 'GW230529_181500']
    if bbh_only:
        for event in non_bbh:
            if event in sampleDict:
                print("Removing ",event)
                sampleDict.pop(event)

    # Loop across events
    for event in sampleDict:
        
        # Uniform draw weights, trimming mass range as necessary
        draw_weights = np.ones(sampleDict[event]['m1'].size)/sampleDict[event]['m1'].size
        draw_weights[sampleDict[event]['m2']<min_mass] = 0
        if max_mass:
            draw_weights[sampleDict[event]['m1']>max_mass] = 0
        sampleDict[event]['downselection_Neff'] = np.sum(draw_weights)**2/np.sum(draw_weights**2)

        # Randomly downselect to the desired number of samples       
        inds_to_keep = np.random.choice(np.arange(sampleDict[event]['m1'].size),size=sample_limit,replace=True,p=draw_weights/np.sum(draw_weights))
        for key in sampleDict[event].keys():
            if key not in ['downselection_Neff', 'log_prior', 'samples']:
                sampleDict[event][key] = sampleDict[event][key][inds_to_keep]

    return sampleDict


def flattenSamples(sampleDict):

    """
    Function to concatenate per-event posterior samples into flat arrays, allowing events to have different numbers of samples.

    Parameters
    ----------
    sampleDict : dict
        Dictionary containing posterior samples for each event, as returned by `getSamples`

    Returns
    -------
    flatSampleDict : dict
        Dictionary of flat sample arrays ('m1', 'm2', 'z', 'dVc_dz', 'Xeff', 'z_prior', 'Xeff_priors'), together with
        'event_ids' (sorted integer event label for each sample) and 'n_per_event' (number of samples in each event)
    """

    # List of events. This will serve to fix the ordering of samples
    # in flattened sets of concatenated samples
    events = list(sampleDict.keys())

    # Concatenate samples across events
    flatSampleDict = {}
    for key in ['m1', 'm2', 'z', 'dVc_dz', 'Xeff', 'z_prior', 'Xeff_priors']:
        flatSampleDict[key] = np.concatenate([sampleDict[event][key] for event in events])

    # Label each sample by its event, and record the number of samples per event
    n_per_event = np.array([sampleDict[event]['m1'].size for event in events])
    flatSampleDict['event_ids'] = np.repeat(np.arange(len(events)), n_per_event)
    flatSampleDict['n_per_event'] = n_per_event.astype(float)

    return flatSampleDict


if __name__=="__main__":

    #test = getSamples()
    #max_m1s = [test[event]['m1'] for event in test]
    #print(np.max(max_m1s))
    #print("Samples: ", len(test))
    test_inj = getInjections(min_mass=0)
    print(np.max(test_inj['m1']), np.min(test_inj['m1']))
    print(np.max(test_inj['m2']), np.min(test_inj['m2']))
    #print("Number of injections:", test_inj['m1'].size)

