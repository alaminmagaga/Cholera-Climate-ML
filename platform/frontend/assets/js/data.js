window.CHF_DATA = {
  meta: {
    issueDate: 'May 21, 2025',
    lastUpdated: 'May 21, 2025 08:30 WAT',
    targetMonth: 'May 2025',
    range: 'May 1 – May 31, 2025'
  },
  states: [
    ['Borno',11.509747,12.978912,.87,'critical'],['Sokoto',13.066667,5.233333,.82,'critical'],['Kano',12.002179,8.591956,.78,'critical'],['Zamfara',12.184415,6.237595,.73,'critical'],['Yobe',12.187141,11.706829,.71,'critical'],
    ['Bauchi',10.315830,9.844166,.69,'elevated'],['Gombe',10.283333,11.166660,.66,'elevated'],['Lagos',6.524379,3.379205,.64,'elevated'],['Adamawa',9.325049,12.438058,.61,'elevated'],['Rivers',4.858076,6.920913,.60,'elevated'],['Katsina',12.983333,7.600000,.59,'elevated'],['Kebbi',11.678124,4.069545,.57,'elevated'],['Jigawa',12.570031,8.940058,.56,'elevated'],['Kaduna',10.516667,7.433332,.54,'elevated'],['Niger',9.081999,8.675277,.53,'elevated'],['Taraba',7.986875,10.980700,.51,'elevated'],
    ['Oyo',7.850000,3.933000,.49,'watch'],['Plateau',8.858300,9.896500,.47,'watch'],['Nasarawa',8.570515,8.308844,.46,'watch'],['Benue',7.350820,8.836275,.45,'watch'],['Delta',5.532462,5.898713,.43,'watch'],['Ogun',6.909833,3.258362,.42,'watch'],['Ondo',7.083333,4.833333,.41,'watch'],['Kogi',7.561891,6.578338,.39,'watch'],['Kwara',8.984799,4.562443,.38,'watch'],['Edo',6.543810,5.898713,.36,'watch'],['Enugu',6.452667,7.510332,.34,'watch'],['Anambra',6.275765,7.006839,.33,'watch'],['Imo',5.521453,6.920913,.31,'watch'],['Akwa Ibom',4.929986,7.872159,.27,'watch'],
    ['Cross River',6.167031,8.660056,.22,'low'],['Abia',5.430890,7.524724,.20,'low'],['Ebonyi',6.177970,7.959286,.18,'low'],['Ekiti',7.665581,5.310250,.16,'low'],['Osun',7.587584,4.562442,.15,'low'],['Bayelsa',4.867776,5.898713,.12,'low']
  ],
  alerts: [
    {id:'ALERT-2025-1782',state:'Borno',type:'Cholera Risk Spike',date:'May 21, 2025',priority:'High Priority',level:'high'},
    {id:'ALERT-2025-1781',state:'Sokoto',type:'WASH Infrastructure Gap',date:'May 21, 2025',priority:'High Priority',level:'high'},
    {id:'ALERT-2025-1779',state:'Kano',type:'Water Contamination',date:'May 20, 2025',priority:'Medium',level:'medium'},
    {id:'ALERT-2025-1776',state:'Yobe',type:'Rainfall Anomaly',date:'May 20, 2025',priority:'Medium',level:'medium'}
  ],
  zones: [
    {zone:'North West',score:.68,level:'Elevated',critical:2,elevated:4,watch:2,low:0},
    {zone:'North East',score:.70,level:'Elevated',critical:2,elevated:3,watch:1,low:0},
    {zone:'North Central',score:.54,level:'Watch',critical:2,elevated:3,watch:4,low:1},
    {zone:'South West',score:.42,level:'Watch',critical:0,elevated:1,watch:3,low:2},
    {zone:'South East',score:.45,level:'Watch',critical:1,elevated:1,watch:2,low:2},
    {zone:'South South',score:.36,level:'Low',critical:0,elevated:1,watch:3,low:2}
  ],
  trend: {
    months:['Dec 2024','Jan 2025','Feb 2025','Mar 2025','Apr 2025','May 2025'],
    critical:[.76,.84,.91,.86,.94,1.00],
    elevated:[.55,.59,.67,.63,.72,.75],
    watch:[.31,.34,.39,.36,.44,.48],
    low:[.08,.10,.14,.12,.19,.22]
  },
  drivers: [
    {name:'Rainfall Anomaly',score:.78,color:'#ef2e2e',icon:'☁'},
    {name:'Water Contamination',score:.72,color:'#f97316',icon:'💧'},
    {name:'Sanitation Gaps',score:.61,color:'#f4ba22',icon:'▣'},
    {name:'Population Displacement',score:.48,color:'#e5ad19',icon:'♟'},
    {name:'Temperature (Anomaly)',score:.39,color:'#22a447',icon:'♨'}
  ],
  boundaryUrl: 'https://raw.githubusercontent.com/davetaz/nigeria-map/refs/heads/gh-pages/data/processed/nigeria_regions.json'
};
