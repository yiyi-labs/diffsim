import {memo} from 'react';
import katex from 'katex';
import 'katex/dist/katex.min.css';
export const Formula=memo(function Formula({tex}:{tex:string}){
 return <div className="formula math-formula" dangerouslySetInnerHTML={{__html:katex.renderToString(tex,{displayMode:true,throwOnError:false,trust:false})}}/>;
});
