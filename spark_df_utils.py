import json
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import pyspark.sql.functions as F
import pyspark.sql.types as T
from pyspark.sql.window import Window

# Doughnut plot function:
def donut_plot(values,lab,annotation_bool,title,bool_legend,save_path,save_fig):
    fig, ax = plt.subplots(figsize=[4, 5]) 

    size = 0.4
    wedges, texts = ax.pie(values, radius=1, wedgeprops=dict(width=size, edgecolor='w'), textprops=dict(color="w",visible=False), labels=lab, startangle=90)

    #bbox_props = dict(boxstyle="square,pad=0.3", fc="w", ec="w", lw=1)
    kw = dict(arrowprops=dict(arrowstyle="-"),
          zorder=0, va="center")

    for ww, p in enumerate(wedges):
       ang = (p.theta2 - p.theta1)/2. + p.theta1
       y = np.sin(np.deg2rad(ang))
       x = np.cos(np.deg2rad(ang))
       horizontalalignment = {-1: "right", 1: "left"}[int(np.sign(x))]
       connectionstyle = "angle,angleA=0,angleB={}".format(ang)
       kw["arrowprops"].update({"connectionstyle": connectionstyle})
       if annotation_bool == 'y':
           ax.annotate('{} ({}%) '.format(values[ww], np.round(values[ww]/sum(values)*100,1) ), xy=(x, y), xytext=(1.1*np.sign(x), 1.1*y), fontsize=22, fontweight='heavy',
           horizontalalignment=horizontalalignment, **kw)

    ax.set(aspect="equal")
    ax.set_title(title, fontweight='bold', fontsize=25)
    
    if bool_legend == 'y':
        handles, etich = ax.get_legend_handles_labels()
        fig.legend(handles, etich, loc='upper center', bbox_to_anchor=(1.3, 0.6), ncol=1, fontsize=17, framealpha=0.5)
    if save_fig:
        plt.savefig(save_path, format='png', bbox_inches='tight', transparent=False, dpi=500)
        # plt.savefig('Doughnut-{}.png'.format(title), format='png', bbox_inches='tight', transparent=True, dpi=500)
    fig.show()
    
    return

# Count human labels function:
def count_human_labels(table,title,save_path,save_fig):
    """ Call this function to diplay the portion of pages human labelled against the ones still relying on metadata 
    """
    human_labelled = table.filter((table.is_labelling_success==True) & (F.size('bboxes') >0))
    human_labelled_rows = human_labelled.count()
    humna_labelled_docs = human_labelled.select('doc_id').distinct().count()
    total_rows_count = table.count()
    percentage = np.round(table.filter(table.is_labelling_success==True).count() / table.count()*100,1)
    donut_plot([total_rows_count-human_labelled_rows,human_labelled_rows],['Metadata','Human labelled'],'y',title,'y',save_path,save_fig)
    print(f'{human_labelled_rows} labelled pages amount to {humna_labelled_docs} docs')
    return

# Display intents distribution at page-level (function explodes the intents and groups by them):
def page_wise_intent_distribution(table,intent_column_name,title,fig_size,save_path):
    ''' Call this function to display how many times each intents is present in a page
    Pages can have more than one intent, so the total number of occurences is higher than the total of pages
    The function takes in input the table and the column name of the intents column '''
    intents_count = table.select(intent_column_name, F.explode(intent_column_name)).groupBy('col').count().orderBy('count', ascending=False)
    intents_names = intents_count.rdd.map(lambda x: x[0]).collect()
    intents_occurences = intents_count.rdd.map(lambda x: x[1]).collect()
    fig, ax = plt.subplots( figsize=fig_size)
    ax.barh(intents_names, intents_occurences, label='Intents')
    ax.legend(fontsize=18)
    ax.set_xlabel('Pages', fontsize=15)
    fig.suptitle(title+' (Intents number = {})'.format(len(intents_names)), fontsize=18, weight='bold')
    # plt.savefig(save_path, format='png', bbox_inches='tight', transparent=False, dpi=500)
    fig.show()
    return

# Display intents distribution at doc-level (function explodes the intents and groups by intents AND doc_ids):
def doc_wise_intent_distribution(table,intent_column_name,title,fig_size,save_path):
    '''Call this function to display how many times each intents is present in a document
    Documents can have more than one intent, so the total number of occurences is higher than the total of number of documents
    The function takes in input the table and the column name of the intents column '''
    intents_count = table.select('*', F.explode(intent_column_name)).groupBy(['col','doc_id']).count().orderBy('count', ascending=False).groupBy(['col']).count().orderBy('count', ascending=False)
    intents_names = intents_count.rdd.map(lambda x: x[0]).collect()
    intents_occurences = intents_count.rdd.map(lambda x: x[1]).collect()
    fig, ax = plt.subplots( figsize=fig_size)
    ax.barh(intents_names, intents_occurences, label='Intents')
    ax.legend(fontsize=18)
    ax.set_xlabel('Documents', fontsize=15)
    fig.suptitle(title+' (Intents number = {})'.format(len(intents_names)), fontsize=18, weight='bold')
    # plt.savefig(save_path, format='png', bbox_inches='tight', transparent=False, dpi=500)
    fig.show()
    return

# Display how many intents pages have:
def number_of_single_and_multi_intent_pages(table,intent_column_name,save_path):
    grouped_intents = table.groupBy(intent_column_name).count().orderBy('count', ascending=False)
    grouped_intents_names = grouped_intents.rdd.map(lambda x: x[0]).collect()
    max_number_of_intents = 0
    for i in range(len(grouped_intents_names)):
        if len(grouped_intents_names[i])>max_number_of_intents:
            max_number_of_intents = len(grouped_intents_names[i])
    counters = []
    labels = []
    for i in np.linspace(1,max_number_of_intents,max_number_of_intents, dtype=int):
        counters.append(table.filter(F.size(intent_column_name) == int(i) ).count())
        labels.append('{} intent(s)'.format(i))
    donut_plot(counters,labels,'y','How many intents does each page have?','y',save_path,False)

# Display how many intents docs have:
def number_of_single_and_multi_intent_docs(table,intent_column_name,save_path):
    grouped_intents = table.groupBy(intent_column_name).count().orderBy('count', ascending=False)
    grouped_intents_names = grouped_intents.rdd.map(lambda x: x[0]).collect()
    max_number_of_intents = 0
    for i in range(len(grouped_intents_names)):
        if len(grouped_intents_names[i])>max_number_of_intents:
            max_number_of_intents = len(grouped_intents_names[i])
    counters_docs = []
    labels = []
    for i in np.linspace(1,max_number_of_intents,max_number_of_intents, dtype=int):
        counters_docs.append(table.filter(F.size(intent_column_name) == int(i) ).select('doc_id').distinct().count())
        labels.append('{} intent(s)'.format(i))
    donut_plot(counters_docs,labels,'y','How many intents does each doc have?','y',save_path,False)

# Define sampling function:
def sampling_table(table,sample_col_n,samp_thresh):

    # Create dataframe to start the sampling from:
    grouped_intents = table.groupBy(sample_col_n).count().orderBy('count', ascending=False)
    grouped_intents_names = grouped_intents.rdd.map(lambda x: x[0]).collect()
    grouped_intents_occurences = grouped_intents.rdd.map(lambda x: x[1]).collect()
    dataframe = grouped_intents.withColumnRenamed(sample_col_n,'Intents').withColumnRenamed('count','Count')

    # This obtains the number of pages per intent, filters out the intents that do not have enough pages (according to a tunable threshold):
    tmp = dataframe.where(F.col('count') >= samp_thresh)

    # The tmp has only the intent combinations we want to keep. So if we join it with the whole table, we select only pages with those combinations:
    table_thresholded = table.withColumnRenamed(sample_col_n,'Intents').join(tmp, 'Intents')
    
    # Divide in single, double and triple intents dataframes:
    single_intent = table_thresholded.where(F.size('Intents')==1)
    double_intent = table_thresholded.where(F.size('Intents')==2)
    triple_intent = table_thresholded.where(F.size('Intents')==3)

    # Consider first the multi intent ones
    double_triple_intent = table_thresholded.where(F.size('Intents')>1)
    list_with_combinations = double_triple_intent.groupBy('Intents').count().orderBy('count', ascending=False).rdd.map(lambda x: x[0]).collect()
    # Loop through them. If both intents in the class are already present among the previous, then I don't consider that pair. 
    # If one of them is present and the other not, then I consider it, but I need to take that into account when I choose how many pages to have. 
    # Basically, it will be threhold / number of pairs in which the each intent is present (taking the highest one). For example, if "X" intent is present in 3 pairs, the percentage to sample 
    # for that pair will be = (threshold / 3) / threshold. Because I will have it 3 times. 
    flat_list = [intent for combination in list_with_combinations for intent in combination]
    list_without_reps = list(set(flat_list))

    D = {}
    for intent in flat_list:
        counter = 0
        for combination in list_with_combinations:
            if intent in combination:
                counter += 1
        D[intent] = counter

    attempt = double_triple_intent.withColumn('sampling_perc', F.lit(0) )

    df_list = []
    for combination in list_with_combinations:
        tmp = []
        for intent in combination:
            tmp.append(D[intent])
        # Most times one of the intent in the current combination is repeated in other combinations:
        numb = np.max(tmp)
        if len(combination) == 2:
            df_list.append( attempt.where( (F.size('Intents') == 2) & (F.array_contains('Intents',combination[0])) & (F.array_contains('Intents',combination[1])) ).withColumn('sampling_perc', F.lit( (samp_thresh / numb  ) /  F.col('count') ) ) )
        elif len(combination) == 3:
            df_list.append( attempt.where( (F.array_contains('Intents',combination[0])) & (F.array_contains('Intents',combination[1])) & (F.array_contains('Intents',combination[2])) ).withColumn('sampling_perc', F.lit( (samp_thresh / numb  ) /  F.col('count') ) ) )

    for ind in range(len(df_list)):
        if ind == 0:
            new_df = df_list[ind]
        else:
            new_df = new_df.union(df_list[ind])

    # Now that I have the dataframe with the sampling percentages for the multi-intent pages, I need to sample it:
    new_df = new_df.withColumn('idx', F.row_number().over(Window.partitionBy(F.lit(1)).orderBy('count')))
    custom_filter = new_df.select(['idx', 'sampling_perc']).rdd.collectAsMap()
    new_df_sampled = new_df.sampleBy('idx', fractions=custom_filter, seed=13)

    # List of under-represented intents and how many pages are missing:
    underespented_intents = new_df_sampled.select('*',F.explode('Intents')).groupBy('col').count().where(F.col('count')<samp_thresh-samp_thresh*0.03 ).rdd.map(lambda x: x[0]).collect()
    number_of_missing_pages = new_df_sampled.select('*',F.explode('Intents')).groupBy('col').count().where(F.col('count')<samp_thresh-samp_thresh*0.03 ).rdd.map(lambda x: samp_thresh-x[1]).collect()

    #List of fully represented intents:
    full_repr_intents = new_df_sampled.select('*',F.explode('Intents')).groupBy('col').count().where(F.col('count')>=samp_thresh-samp_thresh*0.03 ).rdd.map(lambda x: x[0]).collect()

    # Start with the single intent dataframe:
    new_single_intent = single_intent.withColumn('sampling_perc', F.lit(samp_thresh / F.col('count')) )

    #Then, if one intent is under-represented, I can top it up from the dataframe with single intents, according to how many are missing.
    # I need to add the numbers in number_of_missing_pages to the "count" in the single_intent dataframe:  NO! I need to subtract this number to the threshold, but just for that intent! 

    if len(underespented_intents)> 0:
        for i in range(len(underespented_intents)):
            new_single_intent = new_single_intent.withColumn('sampling_perc',F.when( F.array_contains('Intents',underespented_intents[i]), F.lit( F.lit( number_of_missing_pages[i] / F.col('count')) ) ).otherwise(F.col('sampling_perc')) )

    # Set to 0 the sampling percentage for the intents already fully present:
    for i in range(len(full_repr_intents)):
        new_single_intent = new_single_intent.withColumn('sampling_perc',F.when( F.array_contains('Intents',full_repr_intents[i]), 0 ).otherwise(F.col('sampling_perc')) )

    new_single_intent = new_single_intent.withColumn('idx', F.row_number().over(Window.partitionBy(F.lit(1)).orderBy('count')))
    custom_filter_single = new_single_intent.select(['idx', 'sampling_perc']).rdd.collectAsMap()
    new_single_intent_sampled = new_single_intent.sampleBy('idx', fractions=custom_filter_single, seed=13)

    # Join the two dataframes:
    final_full = new_single_intent_sampled.union(new_df_sampled)

    return final_full

def display_intent_combinations(table,intent_column_name,title,fig_size,save_path,intents_per_comb=None):
    grouped_intents = table.groupBy(intent_column_name).count().orderBy('count', ascending=False)
    grouped_intents_names = grouped_intents.rdd.map(lambda x: x[0]).collect()
    grouped_intents_occurences = grouped_intents.rdd.map(lambda x: x[1]).collect()
    xaxis = np.linspace(1,len(grouped_intents_occurences),len(grouped_intents_occurences))
    
    intent_combs_indexes = []
    for i in range(len(grouped_intents_names)):
        if len(grouped_intents_names[i]) == intents_per_comb:
            intent_combs_indexes.append(i)

    fig, ax = plt.subplots( figsize=fig_size)
    ax.bar(xaxis, grouped_intents_occurences)
    # ax.legend(fontsize=18)
    # ax.set_xlabel('Documents', fontsize=15)
    ax.set_xticks(np.linspace(1,len(grouped_intents_names),len(grouped_intents_names)))
    ax.set_xticklabels(grouped_intents_names, rotation=90, fontsize=11)
    for indexes in intent_combs_indexes:
        # ax.get_xticklabels()[indexes].set_color("white")
        ax.get_xticklabels()[indexes].set_fontsize(14)
        ax.get_xticklabels()[indexes].set_weight("bold")
    if intents_per_comb is None:
        fig.suptitle(title+' ({} combinations)'.format(len(grouped_intents_names)), fontsize=18, weight='bold')
    else:
        fig.suptitle(title+' ({} combinations) -- In bold combinations with {} intent(s)'.format(len(grouped_intents_names),intents_per_comb), fontsize=18, weight='bold')
    # plt.savefig(save_path, format='png', bbox_inches='tight', transparent=False, dpi=500)
    fig.show()
    return